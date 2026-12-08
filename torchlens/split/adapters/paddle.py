"""Paddle generated-eager split replay adapter."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Any

from torchlens.split.errors import SplitRequestError

from ... import _state
from ...backends.paddle._cuda import paddle_cuda_scope
from .._capture_projection import reorder_container_leaves
from .._torch_liveness import release_schedule, segment_retained_ids
from ..boundary import ReplayBoundary
from ..errors import SplitErrorContext, SplitUnsupportedError
from ..frontier import boundary_key_for_node
from ..graph import SplitTraceGraph, SplitTraceNode
from ..ir import SplitRequest
from ..planner import SplitPlan
from ..shape_program import ShapeBinding
from ..validation import nested_allclose
from .base import SegmentBundle, SplitPolicyMixin, boundary_overlay


def _paddle() -> Any:
    """Import Paddle lazily for split adapter operations."""

    import paddle

    return paddle


def _is_tensor_marker(value: Any) -> bool:
    """Return whether a Paddle template leaf marks a tensor producer."""

    return isinstance(value, dict) and value.get("kind") == "tensor" and "label" in value


def _slice_output_by_path(output: Any, path: tuple[Any, ...]) -> Any:
    """Return one output leaf addressed by a Paddle capture path."""

    current = output
    for component in path:
        if isinstance(current, dict):
            current = current[component]
        elif isinstance(component, str) and hasattr(current, component):
            current = getattr(current, component)
        else:
            current = current[component]
    return current


def _flatten_tensor_leaves(value: Any, paddle: Any) -> list[Any]:
    """Collect Paddle tensor leaves in deterministic traversal order."""

    if isinstance(value, paddle.Tensor):
        return [value]
    if isinstance(value, dict):
        leaves: list[Any] = []
        for key in sorted(value, key=repr):
            leaves.extend(_flatten_tensor_leaves(value[key], paddle))
        return leaves
    if isinstance(value, (list, tuple)):
        leaves = []
        for item in value:
            leaves.extend(_flatten_tensor_leaves(item, paddle))
        return leaves
    return []


def _collect_cuda_tensors(component: Any, seen: set[int], out: list[Any], tensor_cls: Any) -> None:
    """Collect embedded template tensors once at blueprint build time."""
    if isinstance(component, tensor_cls):
        if id(component) not in seen:
            seen.add(id(component))
            out.append(component)
        return
    if isinstance(component, dict):
        if _is_tensor_marker(component):
            value = component.get("value")
            if isinstance(value, tensor_cls) and id(value) not in seen:
                seen.add(id(value))
                out.append(value)
            return
        for item in component.values():
            _collect_cuda_tensors(item, seen, out, tensor_cls)
    elif isinstance(component, (tuple, list)):
        for item in component:
            _collect_cuda_tensors(item, seen, out, tensor_cls)


@dataclass(frozen=True, slots=True)
class _PaddleStep:
    """Precompiled Paddle execution step."""

    node: SplitTraceNode
    is_source: bool
    executor: SplitTraceNode | None
    members: tuple[tuple[str, tuple[Any, ...]], ...]
    has_shape_recipe: bool
    release_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _PaddleSegmentBlueprint:
    """Immutable schedule, CUDA tensor inventory, and release plan for a Paddle segment."""

    steps: tuple[_PaddleStep, ...]
    cuda_tensors: tuple[Any, ...]
    boundary_items: tuple[tuple[str, str], ...]


def _build_paddle_blueprint(
    graph: SplitTraceGraph,
    plan: SplitPlan,
    node_ids: frozenset[str],
    *,
    is_suffix: bool,
) -> _PaddleSegmentBlueprint:
    """Pre-group Paddle calls, extract CUDA template handles, and plan releases."""
    retained = segment_retained_ids(graph, plan, is_suffix=is_suffix)
    releases = release_schedule(graph, node_ids, retained)
    call_by_output = graph.replay_call_by_output_id
    recipes = graph.shape_program.recipes if graph.shape_program is not None else {}
    tensor_cls = _paddle().Tensor
    executed: set[str] = set()
    steps: list[_PaddleStep] = []
    cuda_list: list[Any] = []
    seen_cuda: set[int] = set()
    for node in graph.nodes:
        nid = node.canonical_id
        if nid not in node_ids or node.is_input:
            continue
        _collect_cuda_tensors(node.args_template, seen_cuda, cuda_list, tensor_cls)
        _collect_cuda_tensors(node.kwargs_template, seen_cuda, cuda_list, tensor_cls)
        if node.target is None and not node.parents and not node.is_output:
            steps.append(_PaddleStep(node, True, None, (), False, releases.get(nid, ())))
            continue
        call = call_by_output.get(nid)
        call_id = nid if call is None else call.call_id
        if call_id in executed:
            continue
        executed.add(call_id)
        group = (
            (node,)
            if call is None
            else tuple(graph.node_by_id[mid] for mid in call.output_node_ids if mid in node_ids)
        ) or (node,)
        executor = next((m for m in group if m.target is not None), None)
        members = tuple((m.canonical_id, m.output_container_path) for m in group)
        has_recipe = executor is not None and executor.canonical_id in recipes
        steps.append(_PaddleStep(node, False, executor, members, has_recipe, releases.get(nid, ())))
    b_items = tuple(
        (boundary_key_for_node(nid, graph.node_by_id[nid].output_container_path), nid)
        for nid in plan.boundary_node_ids
    )
    return _PaddleSegmentBlueprint(tuple(steps), tuple(cuda_list), b_items)


class _PaddleGeneratedSegmentBase:
    """Shared generated-eager replay helpers for Paddle."""

    segment_kind = "prefix"

    def __init__(
        self,
        *,
        graph: SplitTraceGraph,
        plan: SplitPlan,
        spec: SplitRequest,
        node_ids: frozenset[str],
    ) -> None:
        """Create a generated replay segment."""

        self.graph = graph
        self.plan = plan
        self.spec = spec
        self.node_ids = node_ids
        self._node_by_id = graph.node_by_id
        self._label_to_id = graph.node_id_by_alias
        self._shape_binding: ShapeBinding | None = None
        is_suffix = self.segment_kind == "suffix"
        self._blueprint: _PaddleSegmentBlueprint = graph._segment_blueprint(
            ("paddle", is_suffix, node_ids),
            lambda: _build_paddle_blueprint(graph, plan, node_ids, is_suffix=is_suffix),
        )

    def _context(self, node: SplitTraceNode, reason: str) -> SplitErrorContext:
        """Build an error context for ``node``."""

        return SplitErrorContext(
            backend="paddle",
            split_point=self.spec.boundary,
            module_path=node.module_path,
            op_type=node.op_type,
            layer_label=node.label,
            reason=reason,
            traced_shape=node.output_shape,
            dtype=node.dtype,
        )

    def _resolve_component(
        self,
        component: Any,
        node: SplitTraceNode,
        overlay: dict[str, Any],
    ) -> Any:
        """Resolve one captured Paddle template component."""

        if _is_tensor_marker(component):
            value = component.get("value")
            if self._is_paddle_tensor(value):
                return value
            label = component.get("label")
            if not isinstance(label, str):
                raise SplitUnsupportedError(
                    f"{node.label!r} has an unlabeled Paddle tensor template leaf.",
                    context=self._context(node, "unlabeled tensor template"),
                    code=SplitUnsupportedError.code,
                )
            node_id = self._label_to_id.get(label)
            if node_id is None or node_id not in overlay:
                raise SplitUnsupportedError(
                    f"{node.label!r} references unavailable Paddle parent {label!r}.",
                    context=self._context(node, "missing parent value"),
                    code=SplitUnsupportedError.code,
                )
            return overlay[node_id]
        if isinstance(component, tuple):
            return tuple(self._resolve_component(item, node, overlay) for item in component)
        if isinstance(component, list):
            return [self._resolve_component(item, node, overlay) for item in component]
        if isinstance(component, dict):
            return {
                key: self._resolve_component(value, node, overlay)
                for key, value in component.items()
            }
        return component

    @staticmethod
    def _is_paddle_tensor(value: Any) -> bool:
        """Return whether ``value`` is a Paddle tensor."""

        return isinstance(value, _paddle().Tensor)

    def _rewrite_dynamic_args(
        self,
        step: _PaddleStep,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Rewrite captured batch literals only when this step has a shape recipe."""
        program = self.graph.shape_program
        binding = self._shape_binding
        if (
            not step.has_shape_recipe
            or program is None
            or binding is None
            or binding.batch_size == program.traced_batch_size
        ):
            return args, kwargs
        nid = step.executor.canonical_id if step.executor is not None else step.node.canonical_id
        return (
            program.rewrite(nid, args, binding),
            program.rewrite(nid, kwargs, binding),
        )

    def _reconstruct_args(
        self,
        step: _PaddleStep,
        overlay: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Reconstruct concrete function args for ``step``."""
        node = step.executor or step.node
        if node.args_template is None:
            raise SplitUnsupportedError(
                f"{node.label!r} has no captured Paddle args_template.",
                context=self._context(node, "missing args_template"),
                code=SplitUnsupportedError.code,
            )
        args = tuple(
            self._resolve_component(component, node, overlay) for component in node.args_template
        )
        kwargs = (
            {
                str(key): self._resolve_component(component, node, overlay)
                for key, component in node.kwargs_template.items()
            }
            if node.kwargs_template
            else {}
        )
        return self._rewrite_dynamic_args(step, args, kwargs)

    def _source_value(self, node: SplitTraceNode) -> Any:
        """Return a replay value for source-like nodes."""

        value = getattr(node.op, "out", None)
        if value is None:
            raise SplitUnsupportedError(
                f"{node.label!r} source value is unavailable.",
                context=self._context(node, "missing source value"),
                code=SplitUnsupportedError.code,
            )
        return value

    @staticmethod
    def _is_replay_source_node(node: SplitTraceNode) -> bool:
        """Return whether a target-less node is safe to seed from trace payload."""

        return not node.parents and not node.is_output

    def _execute_nodes(self, overlay: dict[str, Any], *, no_grad: bool) -> dict[str, Any]:
        """Execute precompiled segment steps within hoisted logging/CUDA/grad scopes."""

        with paddle_cuda_scope(overlay, self._blueprint.cuda_tensors):
            return self._execute_nodes_in_context(overlay, no_grad=no_grad)

    def _execute_nodes_in_context(
        self, overlay: dict[str, Any], *, no_grad: bool
    ) -> dict[str, Any]:
        """Execute segment calls once inside hoisted logging and autograd scopes."""
        paddle = _paddle()
        with _state.pause_logging(), paddle.no_grad() if no_grad else nullcontext():
            for step in self._blueprint.steps:
                nid = step.node.canonical_id
                if step.is_source:
                    if (
                        not (step.node.is_buffer and getattr(step.node.op, "out", None) is None)
                        and nid not in overlay
                        and not step.node.is_output
                    ):
                        overlay[nid] = self._source_value(step.node)
                else:
                    executor = step.executor
                    if executor is None or executor.target is None:
                        raise SplitUnsupportedError(
                            f"{step.node.label!r} has no callable target for Paddle split replay.",
                            context=self._context(step.node, "missing callable target"),
                            code=SplitUnsupportedError.code,
                        )
                    args, kwargs = self._reconstruct_args(step, overlay)
                    try:
                        output = executor.target(*args, **kwargs)
                    except Exception as exc:
                        raise SplitUnsupportedError(
                            f"Paddle replay failed at {executor.label!r} ({executor.op_type}): {exc}",
                            context=self._context(executor, "backend replay execution failed"),
                            code=SplitUnsupportedError.code,
                        ) from exc
                    if len(step.members) == 1 and not step.members[0][1]:
                        overlay[step.members[0][0]] = output
                    else:
                        for member_id, path in step.members:
                            overlay[member_id] = _slice_output_by_path(output, path)
                for release_id in step.release_ids:
                    overlay.pop(release_id, None)
        return overlay


class PaddleGeneratedPrefix(_PaddleGeneratedSegmentBase):
    """Generated-eager Paddle prefix segment."""

    segment_kind = "prefix"

    def __call__(
        self,
        *inputs: Any,
        input_kwargs: dict[str, Any] | None = None,
        detach_boundary: bool,
    ) -> ReplayBoundary:
        """Run the prefix and return a replay boundary."""

        paddle = _paddle()
        input_leaves = _flatten_tensor_leaves(inputs, paddle)
        input_leaves.extend(_flatten_tensor_leaves(input_kwargs or {}, paddle))
        if len(input_leaves) != len(self.graph.input_node_ids):
            raise SplitUnsupportedError(
                "Runtime inputs do not match traced Paddle tensor input count.",
                context=SplitErrorContext(
                    backend="paddle",
                    split_point=self.spec.boundary,
                    reason="input count mismatch",
                ),
                code=SplitUnsupportedError.code,
            )
        overlay = dict(zip(self.graph.input_node_ids, input_leaves, strict=True))
        if self.graph.shape_program is not None:
            self._shape_binding = self.graph.shape_program.bind_flat_values(
                input_leaves,
                shape_of=lambda value: tuple(int(dim) for dim in value.shape),
                backend="paddle",
                split_point=self.spec.boundary,
            )
            self.graph.shape_program.require_batch_resolvable(
                self._shape_binding.batch_size,
                self.node_ids,
                backend="paddle",
                split_point=self.spec.boundary,
            )
        self._execute_nodes(overlay, no_grad=detach_boundary or not self.spec.trainable)
        boundary_tensors: dict[str, Any] = {}
        prefix_tensors: dict[str, Any] = {}
        for key, node_id in self._blueprint.boundary_items:
            value = overlay[node_id]
            prefix_tensors[key] = value
            boundary_tensors[key] = (
                value.detach() if detach_boundary and hasattr(value, "detach") else value
            )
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
        if not detach_boundary:
            metadata["prefix_boundary_tensors"] = prefix_tensors
        return ReplayBoundary(
            backend="paddle",
            tensors=boundary_tensors,
            spec=self.plan.boundary_spec,
            metadata=metadata,
        )


class PaddleGeneratedSuffix(_PaddleGeneratedSegmentBase):
    """Generated-eager Paddle suffix segment."""

    segment_kind = "suffix"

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
                backend="paddle",
                split_point=self.spec.boundary,
            )
        suffix_training = bool(boundary.metadata.get("suffix_training_roots"))
        self._execute_nodes(overlay, no_grad=not self.spec.trainable and not suffix_training)
        return self._reconstruct_output(overlay)

    def _output_leaf(self, node: SplitTraceNode, overlay: dict[str, Any]) -> Any:
        """Return one final-output leaf value."""

        if node.canonical_id in overlay:
            return overlay[node.canonical_id]
        for parent in node.parents:
            parent_id = self._label_to_id.get(parent)
            if parent_id in overlay:
                return overlay[parent_id]
        return getattr(node.op, "out", None)

    def _reconstruct_output(self, overlay: dict[str, Any]) -> Any:
        """Reconstruct the traced model output value."""

        output_nodes = [self._node_by_id[node_id] for node_id in self.graph.output_node_ids]
        if not output_nodes:
            if not overlay:
                return None
            return overlay[next(reversed(overlay))]
        spec = next(
            (
                node.output_container_spec
                for node in output_nodes
                if node.output_container_spec is not None
            ),
            None,
        )
        if spec is not None:
            from ..._ir.container import rebuild_container_from_spec

            addressed = [
                (path, self._output_leaf(node, overlay))
                for node in output_nodes
                for path in (node.output_container_paths or (node.output_container_path,))
            ]
            return rebuild_container_from_spec(spec, reorder_container_leaves(spec, addressed))
        leaves = [self._output_leaf(node, overlay) for node in output_nodes]
        if len(leaves) == 1:
            return leaves[0]
        return tuple(leaves)


class PaddleSplitAdapter(SplitPolicyMixin):
    """Paddle split backend adapter."""

    name = "paddle"
    supports_replay = True
    supports_training = True
    supports_boundary_cache = True
    supports_state_placement = False
    allow_callable_target = True

    def is_tensor(self, value: Any) -> bool:
        """Return whether ``value`` is a Paddle tensor."""

        return isinstance(value, _paddle().Tensor)

    def shape(self, value: Any) -> tuple[int, ...] | None:
        """Return tensor shape."""

        if not self.is_tensor(value):
            return None
        return tuple(int(dim) for dim in value.shape)

    def dtype_name(self, value: Any) -> str | None:
        """Return tensor dtype name."""

        dtype = getattr(value, "dtype", None)
        return None if dtype is None else str(dtype)

    def requires_grad(self, value: Any) -> bool | None:
        """Return Paddle autograd flag."""

        stop_gradient = getattr(value, "stop_gradient", None)
        return None if stop_gradient is None else not bool(stop_gradient)

    def detach(self, value: Any) -> Any:
        """Detach tensor values."""

        return value.detach() if hasattr(value, "detach") else value

    def clone(self, value: Any) -> Any:
        """Clone tensor values."""

        paddle = _paddle()
        with paddle_cuda_scope(value):
            return paddle.clone(value) if self.is_tensor(value) else value

    def resize_batch(self, value: Any, axis: int, batch_size: int) -> Any:
        """Select cyclic batch rows on the source Paddle device."""

        if not self.is_tensor(value):
            return value
        current = int(value.shape[axis])
        if current <= 0:
            raise SplitRequestError(
                "Cannot resize an empty batch axis.",
                code=SplitRequestError.code,
            )
        paddle = _paddle()
        with paddle_cuda_scope(value):
            indexes = paddle.to_tensor(
                [index % current for index in range(batch_size)], dtype="int64", place=value.place
            )
            return paddle.index_select(value, indexes, axis=axis)

    def to_device(self, value: Any, device: Any) -> Any:
        """Move tensor values to a device when Paddle exposes the method."""

        if not self.is_tensor(value):
            return value
        device_text = str(device)
        with paddle_cuda_scope(value):
            if device_text == "cpu" and hasattr(value, "cpu"):
                return value.cpu()
            if device_text.startswith(("gpu", "cuda")) and hasattr(value, "cuda"):
                return value.cuda()
        return value

    def collate(self, values: list[Any]) -> Any:
        """Stack Paddle tensor values."""

        paddle = _paddle()
        if values and isinstance(values[0], paddle.Tensor):
            with paddle_cuda_scope(values):
                return paddle.stack(values)
        return list(values)

    def zeros_like(self, value: Any) -> Any:
        """Return zeros like a tensor."""

        with paddle_cuda_scope(value):
            return _paddle().zeros_like(value)

    def allclose(self, left: Any, right: Any, *, atol: float, rtol: float) -> bool:
        """Return whether two tensors are numerically close."""

        paddle = _paddle()
        if isinstance(left, paddle.Tensor) and isinstance(right, paddle.Tensor):
            with paddle_cuda_scope(left, right):
                return bool(paddle.allclose(left, right, atol=atol, rtol=rtol).item())
        return left == right

    def validate_equivalence(
        self,
        runtime: Any,
        model: Any,
        inputs: tuple[Any, ...],
        **options: Any,
    ) -> bool:
        """Compare native and split outputs while restoring the caller's CUDA context."""

        input_kwargs = options.get("input_kwargs")
        state = model.state_dict() if isinstance(model, _paddle().nn.Layer) else None
        with paddle_cuda_scope(inputs, input_kwargs, state):
            full_output = model(*inputs, **(input_kwargs or {}))
            replay_output = runtime.replay(*inputs, input_kwargs=input_kwargs)
            return nested_allclose(
                self,
                full_output,
                replay_output,
                atol=options.get("atol", 1e-5),
                rtol=options.get("rtol", 1e-4),
            )

    def build_segments(
        self,
        graph: SplitTraceGraph,
        plan: SplitPlan,
        spec: SplitRequest,
    ) -> SegmentBundle:
        """Build Paddle generated-eager prefix/suffix segments."""

        prefix = PaddleGeneratedPrefix(
            graph=graph,
            plan=plan,
            spec=spec,
            node_ids=plan.prefix_node_ids,
        )
        training_prefix = PaddleGeneratedPrefix(
            graph=graph,
            plan=plan,
            spec=(
                spec
                if spec.trainable
                else replace(spec, features=replace(spec.features, training=True))
            ),
            node_ids=plan.prefix_node_ids,
        )
        suffix = PaddleGeneratedSuffix(
            graph=graph,
            plan=plan,
            spec=spec,
            node_ids=plan.suffix_node_ids,
        )
        return SegmentBundle(prefix=prefix, training_prefix=training_prefix, suffix=suffix)


__all__ = ("PaddleGeneratedPrefix", "PaddleGeneratedSuffix", "PaddleSplitAdapter")
