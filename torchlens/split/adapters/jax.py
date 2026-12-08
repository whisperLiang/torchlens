"""JAX native-IR split replay adapter."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any

from torchlens.split.errors import SplitRequestError

from ..._ir.container import rebuild_container_from_spec
from ..._utils.collections import _path_component_key
from ...backends.jax.jaxpr import (
    JaxEquationCapture,
    JaxRegionCapture,
    _evaluate_closed_jaxpr_no_capture,
    replay_equation,
)
from .._capture_projection import reorder_container_leaves
from .._torch_liveness import release_schedule, segment_retained_ids
from ..boundary import ReplayBoundary
from ..errors import SplitErrorContext, SplitUnsupportedError
from ..frontier import boundary_key_for_node
from ..graph import SplitTraceGraph, SplitTraceNode
from ..ir import SplitRequest
from ..planner import SplitPlan
from ..shape_program import ShapeBinding
from .base import SegmentBundle, SplitPolicyMixin, boundary_overlay


def _jax() -> Any:
    """Import JAX lazily for split adapter operations."""

    import jax

    return jax


def _jnp() -> Any:
    """Import jax.numpy lazily for split adapter operations."""

    import jax.numpy as jnp

    return jnp


def _slice_output_by_path(output: Any, path: tuple[Any, ...]) -> Any:
    """Return one output leaf addressed by a container path."""

    current = output
    for component in path:
        component = _jax_tree_key(component)
        if isinstance(current, dict):
            current = current[component]
        elif isinstance(component, str) and hasattr(current, component):
            current = getattr(current, component)
        else:
            current = current[component]
    return current


def _jax_tree_key(component: Any) -> Any:
    """Convert a JAX tree path entry to a native container key."""

    component = _path_component_key(component)
    if hasattr(component, "key"):
        return component.key
    if hasattr(component, "idx"):
        return component.idx
    return component


def _is_jax_tensor(value: Any) -> bool:
    """Return whether ``value`` is a JAX array-like tensor."""

    jax = _jax()
    array_type = getattr(jax, "Array", ())
    if array_type and isinstance(value, array_type):
        return True
    module = type(value).__module__
    return (
        hasattr(value, "shape")
        and hasattr(value, "dtype")
        and (module.startswith("jax") or module.startswith("jaxlib"))
    )


def _flatten_tensor_leaves(value: Any) -> list[Any]:
    """Collect JAX tensor leaves in deterministic traversal order."""

    if _is_jax_tensor(value):
        return [value]
    if isinstance(value, dict):
        leaves: list[Any] = []
        for key in sorted(value, key=repr):
            leaves.extend(_flatten_tensor_leaves(value[key]))
        return leaves
    if isinstance(value, (list, tuple)):
        leaves = []
        for item in value:
            leaves.extend(_flatten_tensor_leaves(item))
        return leaves
    try:
        leaves = _jax().tree_util.tree_leaves(value)
    except (TypeError, ValueError, RuntimeError):
        return []
    if len(leaves) == 1 and leaves[0] is value:
        return []
    flattened: list[Any] = []
    for item in leaves:
        if _is_jax_tensor(item):
            flattened.append(item)
    return flattened


@dataclass(frozen=True, slots=True)
class _JaxStep:
    """Precompiled JAX segment execution step."""

    node: SplitTraceNode
    kind: str
    parent_positions: tuple[tuple[int, str], ...]
    parent_ids: tuple[str, ...]
    has_shape_recipe: bool
    slice_output: bool
    release_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _JaxSegmentBlueprint:
    """Immutable schedule, frontier bindings, and release plan for a JAX segment."""

    steps: tuple[_JaxStep, ...]
    boundary_items: tuple[tuple[str, str], ...]
    boundary_ids: tuple[str, ...]


def _jax_context(spec: SplitRequest, node: SplitTraceNode, reason: str) -> SplitErrorContext:
    """Build an error context for ``node``."""
    return SplitErrorContext(
        backend="jax",
        split_point=spec.boundary,
        module_path=node.module_path,
        op_type=node.op_type,
        layer_label=node.label,
        reason=reason,
        traced_shape=node.output_shape,
        dtype=node.dtype,
    )


def _jax_parent_positions(
    graph: SplitTraceGraph, spec: SplitRequest, node: SplitTraceNode, capture: Any
) -> tuple[tuple[int, str], ...]:
    """Validate and pre-resolve positional parent IDs once at blueprint build time."""
    if not isinstance(capture, (JaxEquationCapture, JaxRegionCapture)):
        return ()
    inputs = capture.input_values
    positions = getattr(node.op, "parent_arg_positions", {}).get("args", {})
    aliases = graph.node_id_by_alias
    resolved: list[tuple[int, str]] = []
    for position, parent_label in positions.items():
        if not isinstance(position, int) or position < 0 or position >= len(inputs):
            label = (
                "invalid parent position"
                if isinstance(capture, JaxEquationCapture)
                else "invalid region parent position"
            )
            raise SplitUnsupportedError(
                f"{node.label!r} has invalid JAX parent arg position {position!r}.",
                context=_jax_context(spec, node, label),
                code=SplitUnsupportedError.code,
            )
        parent_id = aliases.get(str(parent_label))
        resolved.append((position, str(parent_label) if parent_id is None else parent_id))
    return tuple(resolved)


def _build_jax_blueprint(
    graph: SplitTraceGraph,
    plan: SplitPlan,
    spec: SplitRequest,
    node_ids: frozenset[str],
    *,
    is_suffix: bool,
) -> _JaxSegmentBlueprint:
    """Compile JAX steps, release schedule, and boundary items once per partition."""
    retained = segment_retained_ids(graph, plan, is_suffix=is_suffix)
    releases = release_schedule(graph, node_ids, retained)
    aliases = graph.node_id_by_alias
    recipes = graph.shape_program.recipes if graph.shape_program is not None else {}
    steps: list[_JaxStep] = []
    for node in graph.nodes:
        nid = node.canonical_id
        if nid not in node_ids or node.is_input or (node.is_output and node.target is None):
            continue
        capture = node.target
        if capture is None and not node.parents and not node.is_output:
            steps.append(_JaxStep(node, "source", (), (), False, False, releases.get(nid, ())))
            continue
        kind = "region" if isinstance(capture, JaxRegionCapture) else "equation"
        p_ids = tuple(aliases.get(p, p) for p in node.parents)
        p_pos = (
            ()
            if kind == "region" and getattr(capture, "kind", None) == "region_output"
            else _jax_parent_positions(graph, spec, node, capture)
        )
        steps.append(
            _JaxStep(
                node=node,
                kind=kind,
                parent_positions=p_pos,
                parent_ids=p_ids,
                has_shape_recipe=nid in recipes,
                slice_output=not node.is_output and bool(node.output_container_path),
                release_ids=releases.get(nid, ()),
            )
        )
    b_items = tuple(
        (boundary_key_for_node(nid, graph.node_by_id[nid].output_container_path), nid)
        for nid in plan.boundary_node_ids
    )
    return _JaxSegmentBlueprint(
        steps=tuple(steps),
        boundary_items=b_items,
        boundary_ids=tuple(nid for _k, nid in b_items),
    )


class _JaxGeneratedSegmentBase:
    """Shared JAX native-IR replay helpers."""

    segment_kind = "prefix"

    def __init__(
        self,
        *,
        graph: SplitTraceGraph,
        plan: SplitPlan,
        spec: SplitRequest,
        node_ids: frozenset[str],
    ) -> None:
        """Create a generated JAX replay segment."""

        self.graph = graph
        self.plan = plan
        self.spec = spec
        self.node_ids = node_ids
        self._node_by_id = graph.node_by_id
        self._label_to_id = graph.node_id_by_alias
        is_suffix = self.segment_kind == "suffix"
        self._blueprint: _JaxSegmentBlueprint = graph._segment_blueprint(
            ("jax", is_suffix, node_ids),
            lambda: _build_jax_blueprint(graph, plan, spec, node_ids, is_suffix=is_suffix),
        )
        self._jit_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._jit_seen_keys: OrderedDict[tuple[Any, ...], None] = OrderedDict()
        self._jit_disabled = False

    def _context(self, node: SplitTraceNode, reason: str) -> SplitErrorContext:
        """Build an error context for ``node``."""
        return _jax_context(self.spec, node, reason)

    @staticmethod
    def _is_replay_source_node(node: SplitTraceNode) -> bool:
        """Return whether a target-less node is safe to seed from trace payload."""

        return not node.parents and not node.is_output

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

    def _params_override(
        self,
        capture: JaxEquationCapture,
        step: _JaxStep,
        shape_binding: ShapeBinding | None,
    ) -> dict[str, Any] | None:
        """Return dynamic-batch rewritten primitive params when needed."""
        if not step.has_shape_recipe or shape_binding is None:
            return None
        shape_program = self.graph.shape_program
        if shape_program is None or shape_binding.batch_size == shape_program.traced_batch_size:
            return None
        rewritten = {
            key: shape_program.rewrite(step.node.canonical_id, value, shape_binding)
            for key, value in capture.params.items()
        }
        return None if rewritten == dict(capture.params) else rewritten

    def _resolved_inputs(
        self,
        capture: Any,
        step: _JaxStep,
        overlay: dict[str, Any],
    ) -> tuple[Any, ...]:
        """Rebuild primitive or region inputs using pre-resolved parent IDs."""
        inputs = list(capture.input_values)
        for position, parent_id in step.parent_positions:
            if parent_id not in overlay:
                raise SplitUnsupportedError(
                    f"{step.node.label!r} references unavailable JAX parent {parent_id!r}.",
                    context=self._context(step.node, "missing parent value"),
                    code=SplitUnsupportedError.code,
                )
            inputs[position] = overlay[parent_id]
        return tuple(inputs)

    def _execute_jax_step(
        self, step: _JaxStep, overlay: dict[str, Any], shape_binding: ShapeBinding | None
    ) -> Any:
        """Execute one captured JAX primitive or region equation."""
        node = step.node
        capture = node.target
        if step.kind == "region" and isinstance(capture, JaxRegionCapture):
            if capture.kind == "region_output":
                return next(
                    (overlay[pid] for pid in step.parent_ids if pid in overlay),
                    capture.input_values[0],
                )
            inputs = self._resolved_inputs(capture, step, overlay)
            try:
                if capture.primitive in {"custom_jvp_call", "custom_vjp_call"}:
                    outputs = _evaluate_closed_jaxpr_no_capture(
                        capture.params["call_jaxpr"], inputs
                    )
                else:
                    result = capture.primitive_obj.bind(*inputs, **capture.params)
                    outputs = tuple(result if capture.primitive_obj.multiple_results else (result,))
            except Exception as exc:
                raise SplitUnsupportedError(
                    f"JAX region replay failed for {node.label!r}: {exc}",
                    context=self._context(node, "JAX region replay failed"),
                    code=SplitUnsupportedError.code,
                ) from exc
            return outputs[0] if len(outputs) == 1 else tuple(outputs)
        if not isinstance(capture, JaxEquationCapture):
            raise SplitUnsupportedError(
                f"{node.label!r} has no JAX equation capture.",
                context=self._context(node, "missing JAX equation capture"),
                code=SplitUnsupportedError.code,
            )
        try:
            params = self._params_override(capture, step, shape_binding)
            outputs = replay_equation(
                capture if params is None else replace(capture, params=params),
                self._resolved_inputs(capture, step, overlay),
            )
        except Exception as exc:
            raise SplitUnsupportedError(
                f"JAX split replay failed for {node.label!r}: {exc}",
                context=self._context(node, "JAX primitive replay failed"),
                code=SplitUnsupportedError.code,
            ) from exc
        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    def _execute_steps(
        self, overlay: dict[str, Any], shape_binding: ShapeBinding | None = None
    ) -> dict[str, Any]:
        """Execute precompiled segment steps into ``overlay``, releasing dead values."""
        for step in self._blueprint.steps:
            nid = step.node.canonical_id
            if step.kind == "source":
                if nid not in overlay and not step.node.is_output:
                    overlay[nid] = self._source_value(step.node)
            else:
                output = self._execute_jax_step(step, overlay, shape_binding)
                overlay[nid] = (
                    _slice_output_by_path(output, step.node.output_container_path)
                    if step.slice_output
                    else output
                )
            for release_id in step.release_ids:
                overlay.pop(release_id, None)
        return overlay

    def _run_jit_cached(
        self,
        cache_key: tuple[Any, ...],
        in_keys: tuple[str, ...],
        in_values: tuple[Any, ...],
        out_keys: tuple[str, ...],
        shape_binding: ShapeBinding | None,
    ) -> tuple[Any, ...] | None:
        """Run a bounded per-shape ``jax.jit`` executable or fall back cleanly."""
        if self._jit_disabled or len(self._blueprint.steps) < 2 or not out_keys:
            return None
        jax = _jax()
        tracer_cls = getattr(jax.core, "Tracer", ())
        if (tracer_cls and any(isinstance(v, tracer_cls) for v in in_values)) or not all(
            _is_jax_tensor(v) for v in in_values
        ):
            return None
        fn = self._jit_cache.get(cache_key)
        if fn is not None:
            self._jit_cache.move_to_end(cache_key)
        elif cache_key not in self._jit_seen_keys:
            # Defer XLA compilation past the first call per shape so one-shot
            # validation runtimes (e.g. prepare_graph batch probe) stay eager.
            self._jit_seen_keys[cache_key] = None
            if len(self._jit_seen_keys) > 32:
                self._jit_seen_keys.popitem(last=False)
            return None
        else:

            def _compiled_fn(*args: Any) -> tuple[Any, ...]:
                local_overlay = dict(zip(in_keys, args, strict=True))
                self._execute_steps(local_overlay, shape_binding)
                return tuple(local_overlay[k] for k in out_keys)

            fn = jax.jit(_compiled_fn)
            self._jit_cache[cache_key] = fn
            if len(self._jit_cache) > 8:
                self._jit_cache.popitem(last=False)
        try:
            return tuple(fn(*in_values))
        except (
            TypeError,
            ValueError,
            RuntimeError,
            AttributeError,
            KeyError,
            IndexError,
            NotImplementedError,
            SplitUnsupportedError,
        ):
            self._jit_disabled = True
            self._jit_cache.pop(cache_key, None)
            return None


class JaxGeneratedPrefix(_JaxGeneratedSegmentBase):
    """Generated-eager JAX prefix segment."""

    segment_kind = "prefix"

    def _eval_prefix_tensors(
        self,
        input_leaves: list[Any],
        runtime_batch_size: int | None,
        shape_binding: ShapeBinding | None,
    ) -> dict[str, Any]:
        """Compute boundary tensors via bounded JIT cache or eager segment replay."""
        in_tuple = tuple(input_leaves)
        jit_key = (
            "prefix",
            runtime_batch_size,
            tuple(tuple(int(d) for d in v.shape) if _is_jax_tensor(v) else None for v in in_tuple),
        )
        bp = self._blueprint
        jit_outputs = self._run_jit_cached(
            jit_key, self.graph.input_node_ids, in_tuple, bp.boundary_ids, shape_binding
        )
        if jit_outputs is not None:
            return {
                key: value
                for (key, _nid), value in zip(bp.boundary_items, jit_outputs, strict=True)
            }
        overlay = dict(zip(self.graph.input_node_ids, input_leaves, strict=True))
        self._execute_steps(overlay, shape_binding)
        return {key: overlay[nid] for key, nid in bp.boundary_items}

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
                "Runtime inputs do not match traced JAX tensor input count.",
                context=SplitErrorContext(
                    backend="jax",
                    split_point=self.spec.boundary,
                    reason="input count mismatch",
                ),
                code=SplitUnsupportedError.code,
            )
        shape_binding: ShapeBinding | None = None
        if self.graph.shape_program is not None:
            shape_binding = self.graph.shape_program.bind_flat_values(
                input_leaves,
                shape_of=lambda value: tuple(int(dim) for dim in value.shape),
                backend="jax",
                split_point=self.spec.boundary,
            )
            self.graph.shape_program.require_batch_resolvable(
                shape_binding.batch_size,
                self.node_ids,
                backend="jax",
                split_point=self.spec.boundary,
            )
        runtime_batch_size = None if shape_binding is None else shape_binding.batch_size
        boundary_tensors = self._eval_prefix_tensors(
            input_leaves, runtime_batch_size, shape_binding
        )
        metadata: dict[str, Any] = {
            "split_id": self.plan.split_id,
            "graph_shape_hash": self.graph.graph_shape_hash,
            "batch_symbol": self.spec.batch_symbol,
            "runtime_batch_size": runtime_batch_size,
            "shape_program_hash": (
                None if self.graph.shape_program is None else self.graph.shape_program.fingerprint
            ),
            "device_policy": self.spec.device_policy,
            "supports_prefix_backward": not detach_boundary,
        }
        if not detach_boundary:
            metadata["prefix_boundary_tensors"] = dict(boundary_tensors)
            metadata["prefix_inputs"] = inputs
            metadata["prefix_input_kwargs"] = input_kwargs
        return ReplayBoundary(
            backend="jax",
            tensors=boundary_tensors,
            spec=self.plan.boundary_spec,
            metadata=metadata,
        )


class JaxGeneratedSuffix(_JaxGeneratedSegmentBase):
    """Generated-eager JAX suffix segment."""

    segment_kind = "suffix"

    def __call__(self, boundary: ReplayBoundary) -> Any:
        """Run the suffix from ``boundary`` and reconstruct final output."""

        overlay = boundary_overlay(boundary, self.plan)
        runtime_batch_size = boundary.metadata.get("runtime_batch_size")
        shape_binding: ShapeBinding | None = None
        if self.graph.shape_program is not None and runtime_batch_size is not None:
            shape_binding = self.graph.shape_program.binding_from_batch(int(runtime_batch_size))
            self.graph.shape_program.require_batch_resolvable(
                int(runtime_batch_size),
                self.node_ids,
                backend="jax",
                split_point=self.spec.boundary,
            )
        bp = self._blueprint
        out_ids = self.graph.output_node_ids
        in_keys = tuple(bp.boundary_ids)
        in_values = tuple(overlay[k] for k in in_keys)
        jit_key = (
            "suffix",
            runtime_batch_size,
            tuple(
                (k, tuple(int(d) for d in v.shape) if _is_jax_tensor(v) else None)
                for k, v in zip(in_keys, in_values, strict=True)
            ),
        )
        can_jit = bool(out_ids) and all(nid in self.node_ids for nid in out_ids)
        jit_outputs = (
            self._run_jit_cached(jit_key, in_keys, in_values, out_ids, shape_binding)
            if can_jit
            else None
        )
        if jit_outputs is not None:
            overlay.update(zip(out_ids, jit_outputs, strict=True))
        else:
            self._execute_steps(overlay, shape_binding)
        return self._reconstruct_output(overlay)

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
            f"Final output {node.canonical_id!r} has no available replay value.",
            context=self._context(node, "missing output replay value"),
            code=SplitUnsupportedError.code,
        )

    def _reconstruct_output(self, overlay: dict[str, Any]) -> Any:
        """Reconstruct the traced model output value."""

        output_nodes = [self._node_by_id[node_id] for node_id in self.graph.output_node_ids]
        if not output_nodes:
            raise SplitUnsupportedError(
                "JAX split replay requires explicitly recorded final outputs.",
                context=SplitErrorContext(
                    backend="jax",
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
                return rebuild_container_from_spec(
                    spec,
                    reorder_container_leaves(spec, leaves),
                )
            except ValueError as exc:
                raise SplitUnsupportedError(
                    "JAX output records do not match the recorded container specification.",
                    context=self._context(output_nodes[0], "invalid output container records"),
                    code=SplitUnsupportedError.code,
                ) from exc
        if len(leaves) == 1 and not leaves[0][0]:
            return leaves[0][1]
        raise SplitUnsupportedError(
            "JAX container outputs require an explicitly recorded container specification.",
            context=self._context(output_nodes[0], "missing output container specification"),
            code=SplitUnsupportedError.code,
        )


class JaxSplitAdapter(SplitPolicyMixin):
    """JAX split backend adapter."""

    name = "jax"
    supports_replay = True
    supports_training = True
    supports_boundary_cache = True
    supports_state_placement = False
    native_target_types = frozenset({"JaxEquationCapture", "JaxRegionCapture"})

    def is_tensor(self, value: Any) -> bool:
        """Return whether ``value`` is a JAX tensor."""

        return _is_jax_tensor(value)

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
        """Return no eager autograd flag for JAX arrays."""

        del value
        return None

    def detach(self, value: Any) -> Any:
        """Detach tensor values; JAX arrays are immutable values."""

        return value

    def clone(self, value: Any) -> Any:
        """Clone tensor values."""

        return _jnp().array(value) if self.is_tensor(value) else value

    def resize_batch(self, value: Any, axis: int, batch_size: int) -> Any:
        """Select cyclic batch rows on the source JAX device."""

        if not self.is_tensor(value):
            return value
        current = int(value.shape[axis])
        if current <= 0:
            raise SplitRequestError(
                "Cannot resize an empty batch axis.",
                code=SplitRequestError.code,
            )
        with _jax().default_device(value.device):
            indexes = _jnp().arange(batch_size) % current
            return _jnp().take(value, indexes, axis=axis)

    def to_device(self, value: Any, device: Any) -> Any:
        """Move tensor values to a device when JAX accepts the device object."""

        if not self.is_tensor(value):
            return value
        try:
            return _jax().device_put(value, device)
        except (TypeError, ValueError, RuntimeError):
            return value

    def collate(self, values: list[Any]) -> Any:
        """Stack JAX tensor values."""

        if values and self.is_tensor(values[0]):
            return _jnp().stack(values)
        return list(values)

    def zeros_like(self, value: Any) -> Any:
        """Return zeros like a tensor."""

        return _jnp().zeros_like(value)

    def allclose(self, left: Any, right: Any, *, atol: float, rtol: float) -> bool:
        """Return whether two tensors are numerically close."""

        if self.is_tensor(left) and self.is_tensor(right):
            return bool(_jnp().allclose(left, right, atol=atol, rtol=rtol))
        return left == right

    def build_segments(
        self,
        graph: SplitTraceGraph,
        plan: SplitPlan,
        spec: SplitRequest,
    ) -> SegmentBundle:
        """Build JAX native-IR replay prefix/suffix segments."""

        prefix = JaxGeneratedPrefix(
            graph=graph,
            plan=plan,
            spec=spec,
            node_ids=plan.prefix_node_ids,
        )
        training_prefix = JaxGeneratedPrefix(
            graph=graph,
            plan=plan,
            spec=replace(spec, features=replace(spec.features, training=True)),
            node_ids=plan.prefix_node_ids,
        )
        suffix = JaxGeneratedSuffix(
            graph=graph,
            plan=plan,
            spec=spec,
            node_ids=plan.suffix_node_ids,
        )
        return SegmentBundle(prefix=prefix, training_prefix=training_prefix, suffix=suffix)


__all__ = ("JaxGeneratedPrefix", "JaxGeneratedSuffix", "JaxSplitAdapter")
