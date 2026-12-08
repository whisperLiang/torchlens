"""Generated-eager MLX split replay adapter."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from typing import Any

from torchlens.split.errors import SplitRequestError

from ... import _state
from ..._ir.container import rebuild_container_from_spec
from ...backends.mlx.containers import iter_arrays_with_paths, rebuild_mlx_module
from ...backends.mlx.validation import REPLAY_SLOT, MLXOpCapture
from .._capture_projection import reorder_container_leaves
from ..boundary import ReplayBoundary
from ..errors import SplitBoundaryError, SplitErrorContext, SplitUnsupportedError
from ..graph import SplitTraceGraph, SplitTraceNode
from ..ir import SplitRequest
from ..placement import SegmentName
from ..planner import SplitPlan
from ..shape_program import ShapeBinding
from ._mlx_coordination import MlxStateCoordinator
from ._mlx_devices import mlx_execution_context, resolve_mlx_device
from ._mlx_shapes import (
    _MlxSegmentBlueprint,
    _MlxStep,
    build_mlx_blueprint,
    mlx_shape_templates,
)
from ._mlx_state import MlxStateBinding
from .base import SegmentBundle, SplitPolicyMixin, boundary_overlay


def _mx() -> Any:
    """Import MLX lazily for split replay operations."""

    import mlx.core as mx

    return mx


def _is_mlx_array(value: Any) -> bool:
    """Return whether ``value`` is an MLX array."""

    return isinstance(value, _mx().array)


def _flatten_tensor_leaves(value: Any) -> list[Any]:
    """Collect MLX array leaves in deterministic traversal order."""

    if _is_mlx_array(value):
        return [value]
    if isinstance(value, dict):
        dict_leaves: list[Any] = []
        for key in sorted(value, key=repr):
            dict_leaves.extend(_flatten_tensor_leaves(value[key]))
        return dict_leaves
    if isinstance(value, (list, tuple)):
        sequence_leaves: list[Any] = []
        for item in value:
            sequence_leaves.extend(_flatten_tensor_leaves(item))
        return sequence_leaves
    return []


def _snapshot_inputs(value: Any, memo: dict[int, Any]) -> Any:
    """Retain detached input values for functional prefix recomputation, preserving aliases."""

    if _is_mlx_array(value):
        if id(value) not in memo:
            memo[id(value)] = _mx().stop_gradient(value).astype(value.dtype)
        return memo[id(value)]
    if isinstance(value, dict):
        return {key: _snapshot_inputs(item, memo) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_snapshot_inputs(item, memo) for item in value)
    return value


class _MlxGeneratedSegmentBase:
    """Shared generated-eager MLX replay helpers."""

    def __init__(
        self,
        *,
        graph: SplitTraceGraph,
        plan: SplitPlan,
        spec: SplitRequest,
        segment: SegmentName,
        adapter: Any,
    ) -> None:
        """Create a generated MLX replay segment."""

        self.graph = graph
        self.plan = plan
        self.spec = spec
        self.node_ids = plan.prefix_node_ids if segment == "prefix" else plan.suffix_node_ids
        self.placement = spec.placement.for_segment(segment)
        self._binding = MlxStateBinding(
            graph=graph,
            node_ids=self.node_ids,
            adapter=adapter,
            placement=self.placement,
            own_parameters=spec.trainable,
        )
        self._state = self._binding.state
        self._backward_token = object()
        self._node_by_id = graph.node_by_id
        self._label_to_id = graph.node_id_by_alias
        self._shape_binding: ShapeBinding | None = None
        is_suffix = segment == "suffix"
        self._blueprint: _MlxSegmentBlueprint = graph._segment_blueprint(
            ("mlx", is_suffix, self.node_ids),
            lambda: build_mlx_blueprint(graph, plan, self.node_ids, is_suffix=is_suffix),
        )
        self._resolved_stream: Any = None
        if self.placement.is_explicit:
            dev = self.placement.device
            self._resolved_stream = (
                dev
                if isinstance(dev, _mx().Stream)
                else resolve_mlx_device(dev, split_point=self.spec.boundary)
            )
        input_index_by_identity: dict[int, int] = {}
        self._input_aliases: list[tuple[int, int]] = []
        for index, node_id in enumerate(graph.input_node_ids):
            value = getattr(self._node_by_id[node_id].op, "out", None)
            if value is not None:
                previous = input_index_by_identity.setdefault(id(value), index)
                if previous != index:
                    self._input_aliases.append((index, previous))

    def _context(self, node: SplitTraceNode, reason: str) -> SplitErrorContext:
        """Build an error context for ``node``."""

        return SplitErrorContext(
            backend="mlx",
            split_point=self.spec.boundary,
            module_path=node.module_path,
            op_type=node.op_type,
            layer_label=node.label,
            reason=reason,
            traced_shape=node.output_shape,
            dtype=node.dtype,
        )

    @staticmethod
    def _is_replay_source_node(node: SplitTraceNode) -> bool:
        """Return whether a target-less node is safe to seed from trace payload."""

        return not node.parents and not node.is_output

    def _source_value(self, node: SplitTraceNode) -> Any:
        """Return a replay value for a source-like node."""

        value = getattr(node.op, "out", None)
        if value is None:
            raise SplitUnsupportedError(
                f"{node.label!r} source value is unavailable.",
                context=self._context(node, "missing source value"),
                code=SplitUnsupportedError.code,
            )
        return self._binding.resolve(value)

    def _resolve_parent_value(
        self,
        parent_label: str,
        node: SplitTraceNode,
        overlay: dict[str, Any],
    ) -> Any:
        """Resolve a raw/display/canonical parent label from the replay overlay."""

        parent_id = self._label_to_id.get(parent_label)
        if parent_id is None or parent_id not in overlay:
            raise SplitUnsupportedError(
                f"{node.label!r} references unavailable MLX parent {parent_label!r}.",
                context=self._context(node, "missing parent value"),
                code=SplitUnsupportedError.code,
            )
        return overlay[parent_id]

    def _resolve_template_component(
        self,
        component: Any,
        labels: Any,
        node: SplitTraceNode,
        overlay: dict[str, Any],
    ) -> Any:
        """Resolve replay slots in one captured MLX argument tree."""

        if component is REPLAY_SLOT or _is_mlx_array(component):
            label = next(labels, None)
            if label is None:
                if component is REPLAY_SLOT:
                    raise SplitUnsupportedError(
                        f"{node.label!r} has an unlabeled MLX replay slot.",
                        context=self._context(node, "unlabeled replay slot"),
                        code=SplitUnsupportedError.code,
                    )
                return self._binding.resolve(component)
            return self._resolve_parent_value(str(label), node, overlay)
        if isinstance(component, tuple):
            return tuple(
                self._resolve_template_component(item, labels, node, overlay) for item in component
            )
        if isinstance(component, list):
            return [
                self._resolve_template_component(item, labels, node, overlay) for item in component
            ]
        if isinstance(component, dict):
            return {
                key: self._resolve_template_component(item, labels, node, overlay)
                for key, item in component.items()
            }
        return component

    def _reconstruct_args(
        self,
        step: _MlxStep,
        overlay: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Reconstruct concrete MLX call arguments from captured templates."""
        node = step.node
        capture = node.target
        if not isinstance(capture, MLXOpCapture):
            raise SplitUnsupportedError(
                f"{node.label!r} has no MLX operation capture.",
                context=self._context(node, "missing MLX operation capture"),
                code=SplitUnsupportedError.code,
            )
        program = self.graph.shape_program
        binding = self._shape_binding
        if (
            step.has_shape_recipe
            and program is not None
            and binding is not None
            and binding.batch_size != program.traced_batch_size
        ):
            args_template, kwargs_template = mlx_shape_templates(
                capture, node.canonical_id, program, binding
            )
        else:
            args_template, kwargs_template = capture.args, capture.kwargs
        args = tuple(
            self._resolve_template_component(
                component,
                iter(
                    capture.arg_leaf_labels[index] if index < len(capture.arg_leaf_labels) else ()
                ),
                node,
                overlay,
            )
            for index, component in enumerate(args_template)
        )
        kwargs = (
            {
                key: self._resolve_template_component(
                    component,
                    iter(capture.kwarg_leaf_labels.get(key, ())),
                    node,
                    overlay,
                )
                for key, component in kwargs_template.items()
            }
            if kwargs_template
            else {}
        )
        if capture.module_ref is not None and args and isinstance(args[0], dict):
            args = (rebuild_mlx_module(capture.module_ref, args[0]), *args[1:])
        if self._resolved_stream is not None and step.is_mlx_core:
            kwargs["stream"] = self._resolved_stream
        return args, kwargs

    def _execute_capture(self, step: _MlxStep, overlay: dict[str, Any]) -> Any:
        """Execute one captured MLX operation with replayed parent values."""
        node = step.node
        capture = node.target
        if not isinstance(capture, MLXOpCapture) or not callable(capture.func):
            raise SplitUnsupportedError(
                f"{node.label!r} has no callable MLX operation capture.",
                context=self._context(node, "missing callable target"),
                code=SplitUnsupportedError.code,
            )
        args, kwargs = self._reconstruct_args(step, overlay)
        module_arrays = self._binding.module_arrays(capture, args)
        try:
            with self._binding.random_call(capture) if step.has_rng else nullcontext():
                output = capture.func(*args, **kwargs)
            if (module_arrays or step.has_rng) and self._binding._local_state is None:
                leaves = _flatten_tensor_leaves(output)
                if leaves:
                    _mx().eval(*leaves)
            if module_arrays:
                self._binding.commit_module(module_arrays, args[0])
            return output
        except Exception as exc:
            raise SplitUnsupportedError(
                f"MLX split replay failed for {node.label!r}: {exc}",
                context=self._context(node, "MLX operation replay failed"),
                code=SplitUnsupportedError.code,
            ) from exc

    def _execute_nodes(self, overlay: dict[str, Any]) -> dict[str, Any]:
        """Execute precompiled segment steps once within a single stream context."""
        with (
            _state.pause_logging(),
            mlx_execution_context(self._resolved_stream, split_point=self.spec.boundary),
        ):
            for step in self._blueprint.steps:
                nid = step.node.canonical_id
                if step.is_source:
                    if nid not in overlay and not step.node.is_output:
                        overlay[nid] = self._source_value(step.node)
                else:
                    capture = step.node.target
                    if not isinstance(capture, MLXOpCapture) or not capture.labels_raw:
                        raise SplitUnsupportedError(
                            f"{step.node.label!r} has no executable MLX operation capture.",
                            context=self._context(step.node, "missing MLX operation capture"),
                            code=SplitUnsupportedError.code,
                        )
                    output = self._execute_capture(step, overlay)
                    self._bind_step_outputs(step, capture, output, overlay)
                for release_id in step.release_ids:
                    overlay.pop(release_id, None)
        return overlay

    def _bind_step_outputs(
        self, step: _MlxStep, capture: MLXOpCapture, output: Any, overlay: dict[str, Any]
    ) -> None:
        """Validate native output arity before binding captured array leaves by identity."""
        output_leaves = iter_arrays_with_paths(output, _is_mlx_array)
        if len(output_leaves) != len(step.output_node_ids):
            raise SplitUnsupportedError(
                f"{step.node.label!r} returned {len(output_leaves)} MLX array leaves, "
                f"but the trace records {len(capture.labels_raw)} outputs.",
                context=self._context(step.node, "output arity mismatch"),
                code=SplitUnsupportedError.code,
            )
        for node_id, (value, _path) in zip(step.output_node_ids, output_leaves, strict=True):
            if node_id is not None:
                overlay[node_id] = value

    def bound_state_values(self) -> dict[str, Any]:
        """Return effective state by captured occurrence for migration and recutting."""

        return self._binding.bound_values()

    def trainable_parameters(self) -> list[Any]:
        """Return the segment's unique, consumed trainable parameter arrays."""

        return list(self._binding.parameters().values())


class MlxGeneratedPrefix(_MlxGeneratedSegmentBase):
    """Generated-eager MLX prefix segment."""

    def __call__(
        self,
        *inputs: Any,
        input_kwargs: dict[str, Any] | None = None,
        detach_boundary: bool,
    ) -> ReplayBoundary:
        """Run the prefix and return a replay boundary."""

        input_leaves = _flatten_tensor_leaves(inputs)
        input_leaves.extend(_flatten_tensor_leaves(input_kwargs or {}))
        if len(input_leaves) != len(self.graph.input_node_ids):
            raise SplitUnsupportedError(
                "Runtime inputs do not match traced MLX tensor input count.",
                context=SplitErrorContext(
                    backend="mlx",
                    split_point=self.spec.boundary,
                    reason="input count mismatch",
                ),
                code=SplitUnsupportedError.code,
            )
        for index, previous in self._input_aliases:
            if input_leaves[index] is not input_leaves[previous]:
                raise SplitBoundaryError(
                    "MLX replay inputs must preserve array identities shared during capture.",
                    context=SplitErrorContext(
                        backend="mlx",
                        split_point=self.spec.boundary,
                        reason="input alias mismatch",
                    ),
                    code=SplitBoundaryError.code,
                )
        overlay = dict(zip(self.graph.input_node_ids, input_leaves, strict=True))
        if self.graph.shape_program is not None:
            self._shape_binding = self.graph.shape_program.bind_flat_values(
                input_leaves,
                shape_of=lambda value: tuple(int(dim) for dim in value.shape),
                backend="mlx",
                split_point=self.spec.boundary,
            )
            self.graph.shape_program.require_batch_resolvable(
                self._shape_binding.batch_size,
                self.node_ids,
                backend="mlx",
                split_point=self.spec.boundary,
            )
        with mlx_execution_context(self._resolved_stream):
            saved_before = self._binding.begin_forward() if not detach_boundary else {}
        self._execute_nodes(overlay)
        boundary_tensors = {
            key: self._detach(overlay[nid]) if detach_boundary else overlay[nid]
            for key, nid in self._blueprint.boundary_items
        }
        eval_targets = [v for v in boundary_tensors.values() if _is_mlx_array(v)]
        metadata: dict[str, Any] = {
            "split_id": self.plan.split_id,
            "graph_shape_hash": self.graph.graph_shape_hash,
            "batch_symbol": self.spec.batch_symbol,
            "runtime_batch_size": (
                None if self._shape_binding is None else self._shape_binding.batch_size
            ),
            "shape_program_hash": (
                None if self.graph.shape_program is None else self.graph.shape_program.fingerprint
            ),
            "device_policy": self.spec.device_policy,
            "supports_prefix_backward": not detach_boundary,
        }
        if not detach_boundary and not self._binding.is_replaying:
            self._finalize_training_metadata(
                metadata, inputs, input_kwargs, saved_before, eval_targets
            )
        elif not self._binding.is_replaying and eval_targets:
            with mlx_execution_context(self._resolved_stream):
                _mx().eval(*eval_targets)
        return ReplayBoundary(
            backend="mlx",
            tensors=boundary_tensors,
            spec=self.plan.boundary_spec,
            metadata=metadata,
        )

    def _finalize_training_metadata(
        self,
        metadata: dict[str, Any],
        inputs: Any,
        input_kwargs: Any,
        saved_before: dict[int, Any],
        eval_targets: list[Any],
    ) -> None:
        """Snapshot prefix inputs/state and batch-evaluate boundary outputs."""
        snapshots: dict[int, Any] = {}
        with mlx_execution_context(self._resolved_stream):
            saved_inputs = _snapshot_inputs(inputs, snapshots)
            saved_kwargs = _snapshot_inputs(input_kwargs or {}, snapshots)
            saved_state = {
                entry.source_id: _snapshot_inputs(entry.value, snapshots)
                for entry in self._state.entries()
            }
            eval_targets.extend(snapshots.values())
            if eval_targets:
                _mx().eval(*eval_targets)
        metadata.update(
            prefix_inputs=saved_inputs,
            prefix_input_kwargs=saved_kwargs,
            mlx_prefix_owner=self._backward_token,
            mlx_prefix_state_version=self._state.version,
            mlx_prefix_state_values=saved_state,
            mlx_prefix_replay_state=saved_before,
            mlx_prefix_rng=dict(self._binding.rng_journal),
        )

    @staticmethod
    def _detach(value: Any) -> Any:
        """Return an MLX boundary value detached from any AD graph."""

        return _mx().stop_gradient(value) if _is_mlx_array(value) else value


class MlxGeneratedSuffix(_MlxGeneratedSegmentBase):
    """Generated-eager MLX suffix segment."""

    def __call__(self, boundary: ReplayBoundary) -> Any:
        """Run the suffix from ``boundary`` and reconstruct final output."""

        overlay = boundary_overlay(boundary, self.plan)
        runtime_batch_size = boundary.metadata.get("runtime_batch_size")
        if self.graph.shape_program is not None and runtime_batch_size is not None:
            self._shape_binding = self.graph.shape_program.binding_from_batch(
                int(runtime_batch_size)
            )
            self.graph.shape_program.require_batch_resolvable(
                int(runtime_batch_size),
                self.node_ids,
                backend="mlx",
                split_point=self.spec.boundary,
            )
        self._execute_nodes(overlay)
        result = self._reconstruct_output(overlay)
        if self._binding._local_state is None:
            leaves = _flatten_tensor_leaves(result)
            if leaves:
                with mlx_execution_context(self._resolved_stream):
                    _mx().eval(*leaves)
        return result

    def _output_leaf(self, node: SplitTraceNode, overlay: dict[str, Any]) -> Any:
        """Return one final-output leaf value."""

        if node.canonical_id in overlay:
            return overlay[node.canonical_id]
        if node.target is None:
            if not node.parents:
                return self._source_value(node)
            if len(node.parents) == 1:
                parent_id = self._label_to_id.get(node.parents[0])
                if parent_id in overlay:
                    return overlay[parent_id]
        raise SplitUnsupportedError(
            f"Final output {node.canonical_id!r} has no available MLX replay value.",
            context=self._context(node, "missing output replay value"),
            code=SplitUnsupportedError.code,
        )

    def _reconstruct_output(self, overlay: dict[str, Any]) -> Any:
        """Reconstruct the captured MLX model output container."""

        output_nodes = [self._node_by_id[node_id] for node_id in self.graph.output_node_ids]
        if not output_nodes:
            raise SplitUnsupportedError(
                "MLX split replay requires explicitly recorded final outputs.",
                context=SplitErrorContext(
                    backend="mlx",
                    split_point=self.spec.boundary,
                    reason="missing output records",
                ),
                code=SplitUnsupportedError.code,
            )
        leaves = [
            (path, self._output_leaf(node, overlay))
            for node in output_nodes
            for path in (node.output_container_paths or (node.output_container_path,))
        ]
        spec = next(
            (node.output_container_spec for node in output_nodes if node.output_container_spec),
            None,
        )
        if spec is not None:
            try:
                return rebuild_container_from_spec(spec, reorder_container_leaves(spec, leaves))
            except ValueError as exc:
                raise SplitUnsupportedError(
                    "MLX output records do not match the recorded container specification.",
                    context=self._context(output_nodes[0], "invalid output container records"),
                    code=SplitUnsupportedError.code,
                ) from exc
        if len(leaves) == 1 and not leaves[0][0]:
            return leaves[0][1]
        raise SplitUnsupportedError(
            "MLX split replay requires captured metadata to reconstruct output containers.",
            context=self._context(output_nodes[0], "missing output container metadata"),
            code=SplitUnsupportedError.code,
        )


class MlxSplitAdapter(SplitPolicyMixin):
    """MLX generated-eager split replay adapter."""

    name = "mlx"
    supports_replay = True
    supports_training = True
    supports_boundary_cache = True
    supports_state_placement = True
    native_target_types = frozenset({"MLXOpCapture"})
    native_state_replay = True

    def initialize_runtime_state(self, runtime: Any) -> None:
        """Inventory native module state before callers can replace source-model arrays."""

        from .._mlx_state_io import initialize_mlx_runtime_state

        initialize_mlx_runtime_state(runtime)

    def inherit_runtime_state(self, runtime: Any, segments: SegmentBundle) -> None:
        """Preserve the capture-time named inventory and loaded, unconsumed state."""

        from .._mlx_state_io import inherit_mlx_runtime_state

        inherit_mlx_runtime_state(runtime, segments)

    def state_dict(self, runtime: Any) -> dict[str, Any]:
        """Export the runtime's effective native parameters and buffers."""

        from .._mlx_state_io import mlx_runtime_state_dict

        return mlx_runtime_state_dict(runtime)

    def load_state_dict(self, runtime: Any, state_dict: Mapping[str, Any]) -> None:
        """Synchronize every segment after validating a full native state snapshot."""

        from .._mlx_state_io import load_mlx_runtime_state_dict

        load_mlx_runtime_state_dict(runtime, state_dict)

    def batch_probe_sizes(self, traced_batch: int) -> tuple[int, ...]:
        """Probe B=3 when native train-mode BatchNorm requires a B=2 capture."""

        if traced_batch == 1:
            return (2,)
        return (3,) if traced_batch == 2 else ()

    def validate_equivalence(self, runtime: Any, model: Any, inputs: Any, **options: Any) -> bool:
        """Use identical native random draws and restore running state after comparison."""

        from .._mlx_validation import validate_mlx_equivalence

        return validate_mlx_equivalence(runtime, model, inputs, **options)

    @contextmanager
    def batch_probe_scope(self, segments: SegmentBundle) -> Iterator[None]:
        """Match each random call to the independent native capture during the probe."""

        with ExitStack() as stack:
            for segment in (segments.prefix, segments.suffix):
                binding = segment._binding
                rng = {
                    capture.labels_raw[0]: capture.rng_state
                    for node in segment.graph.nodes
                    if isinstance(capture := node.target, MLXOpCapture)
                    and capture.rng_state is not None
                }
                stack.enter_context(binding.using_random_journal(rng))
            yield

    def is_tensor(self, value: Any) -> bool:
        """Return whether ``value`` is an MLX array."""

        return _is_mlx_array(value)

    def shape(self, value: Any) -> tuple[int, ...] | None:
        """Return an MLX array shape."""

        if not self.is_tensor(value):
            return None
        return tuple(int(dim) for dim in value.shape)

    def dtype_name(self, value: Any) -> str | None:
        """Return an MLX dtype name."""

        dtype = getattr(value, "dtype", None)
        return None if dtype is None else str(dtype)

    def requires_grad(self, value: Any) -> bool | None:
        """Return no eager autograd flag for MLX arrays."""

        del value
        return None

    def detach(self, value: Any) -> Any:
        """Detach an MLX array from automatic differentiation."""

        return _mx().stop_gradient(value) if self.is_tensor(value) else value

    def clone(self, value: Any) -> Any:
        """Clone an MLX array value."""

        return value.astype(value.dtype) if self.is_tensor(value) else value

    def replicate_state(self, value: Any, device: Any, *, trainable: bool) -> Any:
        """Create independent state scheduled on the requested MLX stream."""

        del trainable
        if not self.is_tensor(value):
            return value
        with mlx_execution_context(device):
            return self.clone(self.detach(value))

    def resize_batch(self, value: Any, axis: int, batch_size: int) -> Any:
        """Select cyclic rows on the source MLX device."""

        if not self.is_tensor(value):
            return value
        current = int(value.shape[axis])
        if current <= 0:
            raise SplitRequestError(
                "Cannot resize an empty batch axis.",
                code=SplitRequestError.code,
            )
        indexes = _mx().arange(batch_size, dtype=_mx().int32) % current
        return _mx().take(value, indexes, axis=axis)

    def to_device(self, value: Any, device: Any) -> Any:
        """Schedule a differentiable identity on the requested native MLX stream."""

        if device is None or not self.is_tensor(value):
            return value
        resolved = resolve_mlx_device(device)
        stream = device if isinstance(device, _mx().Stream) else resolved
        return _mx().reshape(value, value.shape, stream=stream)

    def collate(self, values: list[Any]) -> Any:
        """Stack MLX boundary values."""

        if values and self.is_tensor(values[0]):
            return _mx().stack(values)
        return list(values)

    def zeros_like(self, value: Any) -> Any:
        """Return zeros like an MLX array."""

        return _mx().zeros_like(value)

    def allclose(self, left: Any, right: Any, *, atol: float, rtol: float) -> bool:
        """Return whether two MLX arrays are numerically close."""

        if self.is_tensor(left) and self.is_tensor(right):
            result = _mx().allclose(left, right, atol=atol, rtol=rtol)
            _mx().eval(result)
            return bool(result.item())
        return left == right

    def build_segments(
        self,
        graph: SplitTraceGraph,
        plan: SplitPlan,
        spec: SplitRequest,
    ) -> SegmentBundle:
        """Build MLX generated-eager prefix and suffix segments."""

        for placement in (spec.placement.prefix, spec.placement.suffix):
            if placement.is_explicit:
                resolve_mlx_device(placement.device, split_point=spec.boundary)
        prefix = MlxGeneratedPrefix(
            graph=graph,
            plan=plan,
            spec=spec,
            segment="prefix",
            adapter=self,
        )
        suffix = MlxGeneratedSuffix(
            graph=graph,
            plan=plan,
            spec=spec,
            segment="suffix",
            adapter=self,
        )
        MlxStateCoordinator(prefix._binding, suffix._binding)
        return SegmentBundle(
            prefix=prefix, training_prefix=prefix if spec.trainable else None, suffix=suffix
        )


__all__ = ("MlxGeneratedPrefix", "MlxGeneratedSuffix", "MlxSplitAdapter")
