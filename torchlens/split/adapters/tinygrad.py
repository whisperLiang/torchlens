"""tinygrad UOp split replay adapter."""

from __future__ import annotations

from math import prod
from typing import Any

from torchlens.split.errors import SplitRequestError

from ..._ir.container import rebuild_container_from_spec
from ...backends.tinygrad._uop_graph import _replace_uop_source_at_path
from ...backends.tinygrad.backend import (
    TinygradBackend,
    TinygradUOpCapture,
    _source_matches_payload,
)
from .._capture_projection import reorder_container_leaves
from .._tinygrad_state import (
    _TinygradStep,
    build_tinygrad_blueprint,
    is_tinygrad_literal_uop,
    preserve_caller_cuda_context,
    replace_tinygrad_shape_tuple,
    tinygrad_shape_tuple,
)
from ..boundary import ReplayBoundary
from ..errors import SplitErrorContext, SplitUnsupportedError
from ..graph import SplitTraceGraph, SplitTraceNode
from ..ir import SplitRequest
from ..planner import SplitPlan
from ..shape_program import ShapeBinding
from .base import SegmentBundle, SplitPolicyMixin, boundary_overlay


def _tinygrad_tensor_type() -> Any:
    """Return the tinygrad Tensor class."""

    from tinygrad import Tensor

    return Tensor


def _flatten_tensor_leaves(value: Any) -> list[Any]:
    """Collect tinygrad tensor leaves in deterministic traversal order."""

    tensor_type = _tinygrad_tensor_type()
    if isinstance(value, tensor_type):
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
    return []


def _tinygrad_ops() -> Any:
    """Return tinygrad UOp enum values used by split replay."""

    from tinygrad.uop.ops import Ops

    return Ops


def _rewrite_tinygrad_uop_device(
    uop: Any, target_device: str | None, memo: dict[int, Any] | None = None
) -> Any:
    """Rewrite captured DEVICE leaves, visiting each shared UOp once.

    Parameters
    ----------
    uop
        Root of the captured UOp graph to rewrite.
    target_device
        Device requested for this replay, or None to preserve the graph.
    memo
        Per-replay-node cache shared by source and final-root rewrites.

    Returns
    -------
    Any
        Rewritten root, with shared subgraphs retained.
    """

    if target_device is None or not hasattr(uop, "replace"):
        return uop
    ops = _tinygrad_ops()
    rewritten = {} if memo is None else memo
    stack = [(uop, False)]
    while stack:
        node, expanded = stack.pop()
        key = id(node)
        if key in rewritten:
            continue
        if not hasattr(node, "replace"):
            rewritten[key] = node
            continue
        if getattr(node, "op", None) is ops.DEVICE:
            result = (
                node
                if getattr(node, "arg", None) == target_device
                else node.replace(arg=target_device)
            )
        else:
            src = tuple(getattr(node, "src", ()) or ())
            if not expanded and src:
                stack.append((node, True))
                stack.extend((child, False) for child in reversed(src))
                continue
            rewritten_src = tuple(rewritten[id(child)] for child in src)
            result = (
                node
                if all(child is source for child, source in zip(rewritten_src, src, strict=True))
                else node.replace(src=rewritten_src)
            )
        rewritten[key] = result
        # The final-root pass may encounter a source replacement again.
        rewritten[id(result)] = result
    return rewritten[id(uop)]


def _tinygrad_uop_shape(value: Any) -> tuple[int, ...] | None:
    """Return a UOp output shape when tinygrad can infer it."""

    try:
        return tuple(int(dim) for dim in value.shape)
    except Exception:
        return None


class _TinygradGeneratedSegmentBase:
    """Shared tinygrad UOp replay helpers."""

    segment_kind = "prefix"

    def __init__(
        self,
        *,
        graph: SplitTraceGraph,
        plan: SplitPlan,
        spec: SplitRequest,
        node_ids: frozenset[str],
    ) -> None:
        """Create a generated tinygrad replay segment."""

        self.graph = graph
        self.plan = plan
        self.spec = spec
        self.node_ids = node_ids
        self._node_by_id = graph.node_by_id
        self._label_to_id = graph.node_id_by_alias
        self._backend = TinygradBackend()
        self._shape_binding: ShapeBinding | None = None
        self._blueprint = build_tinygrad_blueprint(
            graph,
            plan,
            node_ids,
            is_suffix=self.segment_kind == "suffix",
        )
        self._param_lineage_ids = self._blueprint.param_lineage_ids
        self._const_lineage_ids = self._blueprint.const_lineage_ids

    @property
    def _has_symbolic_batch(self) -> bool:
        """Return whether this capture carries a symbolic batch axis."""

        program = self.graph.shape_program
        return program is not None and bool(program.input_batch_axes)

    @property
    def _dynamic_batch_rewrite_required(self) -> bool:
        """Return whether this call changes an audited symbolic batch extent."""

        program = self.graph.shape_program
        binding = self._shape_binding
        return bool(
            program is not None
            and program.input_batch_axes
            and binding is not None
            and binding.batch_size != program.traced_batch_size
        )

    def _context(self, node: SplitTraceNode, reason: str) -> SplitErrorContext:
        """Build an error context for ``node``."""

        return SplitErrorContext(
            backend="tinygrad",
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

    def _live_param_value(self, node: SplitTraceNode) -> Any | None:
        """Return a live tinygrad parameter handle for a param source node."""

        for param in node.param_refs:
            handle = getattr(param, "_param_ref", None)
            if handle is None:
                handle = getattr(param, "handle", None)
            if self._backend.is_tensor(handle):
                return handle
        return None

    def _live_buffer_value(self, node: SplitTraceNode) -> Any | None:
        """Resolve a BUFFER's capture-time live handle without graph traversal."""

        if node.op_type != "buffer":
            return None
        capture = node.target
        handle = self._live_param_value(node)
        if handle is None:
            handle = getattr(capture, "live_tensor", None)
        if handle is None or not self._backend.is_tensor(handle):
            return None
        captured_shape = _tinygrad_uop_shape(getattr(capture, "uop", None))
        handle_shape = _tinygrad_uop_shape(handle)
        if captured_shape is not None and handle_shape != captured_shape:
            if (
                handle_shape is None
                or prod(handle_shape) != prod(captured_shape)
                or not hasattr(handle, "reshape")
            ):
                return None
            return handle.reshape(captured_shape)
        return handle

    def _tensor_device(self, value: Any) -> str | None:
        """Return a tinygrad tensor device name, if available."""

        if not self._backend.is_tensor(value):
            return None
        device = getattr(value, "device", None)
        return str(device) if device is not None else None

    def _move_source_to_device(self, value: Any, target_device: str | None) -> Any:
        """Move a replay source payload to the suffix boundary device."""

        if target_device is None or not self._backend.is_tensor(value):
            return value
        if self._tensor_device(value) == target_device or not hasattr(value, "to"):
            return value
        moved = value.to(target_device)
        realize = getattr(moved, "realize", None)
        return realize() if callable(realize) else moved

    def _overlay_device(self, overlay: dict[str, Any]) -> str | None:
        """Infer the execution device from boundary or parent tensor values."""

        for value in overlay.values():
            device = self._tensor_device(value)
            if device is not None:
                return device
        return None

    def _source_value(
        self,
        node: SplitTraceNode,
        *,
        preserve_autograd: bool = False,
        target_device: str | None = None,
    ) -> Any:
        """Return a replay value for source-like nodes."""

        if preserve_autograd:
            live_param = self._live_param_value(node)
            if live_param is not None:
                return live_param
            live_param = self._live_buffer_value(node)
            if live_param is not None:
                return live_param
        value = getattr(node.op, "out", None)
        if value is None:
            raise SplitUnsupportedError(
                f"{node.label!r} source value is unavailable.",
                context=self._context(node, "missing source value"),
                code=SplitUnsupportedError.code,
            )
        return self._move_source_to_device(value, target_device)

    def _resolve_parent_value(
        self,
        parent_id: str | None,
        parent_label: str,
        node: SplitTraceNode,
        overlay: dict[str, Any],
    ) -> Any:
        """Resolve a pre-mapped canonical parent ID from the replay overlay."""

        if parent_id is None or parent_id not in overlay:
            raise SplitUnsupportedError(
                f"{node.label!r} references unavailable tinygrad parent {parent_label!r}.",
                context=self._context(node, "missing parent value"),
                code=SplitUnsupportedError.code,
            )
        return overlay[parent_id]

    def _parameter_parent_uop(
        self,
        node: SplitTraceNode,
        parent: SplitTraceNode,
        value: Any,
    ) -> Any:
        """Broadcast a fixed parameter branch to a dynamic elementwise shape.

        tinygrad's lazy UOp builder emits an explicit ``EXPAND`` for a
        singleton parameter axis when the native forward is first traced at a
        larger batch.  Replaying a canonical B=1 UOp verbatim leaves that
        branch at ``(1, ...)``; unlike the eager Tensor API, the low-level UOp
        ``MUL``/``ADD`` nodes do not perform implicit broadcasting and reject
        the otherwise valid ``(B, ...)`` combination.  Insert the same lazy
        expand when a parameter-only parent has singleton dimensions that must
        match the current node's runtime shape.  No values are realized or
        mutated here.
        """

        from tinygrad.uop import GroupOp

        if getattr(getattr(node.target, "uop", None), "op", None) not in GroupOp.ALU:
            return getattr(value, "uop", value)
        if not self._dynamic_batch_rewrite_required or self.graph.shape_program is None:
            return getattr(value, "uop", value)
        if not self._is_parameter_lineage(parent) or not self._backend.is_tensor(value):
            return getattr(value, "uop", value)
        target_shape = self.graph.shape_program.value_shape(
            node.canonical_id,
            self._shape_binding,
        )
        if target_shape is None:
            return value.uop
        try:
            source_shape = tuple(int(dim) for dim in value.shape)
        except (AttributeError, TypeError, ValueError, RuntimeError):
            return value.uop
        if len(source_shape) != len(target_shape):
            return value.uop
        if any(
            source != target and source != 1
            for source, target in zip(source_shape, target_shape, strict=True)
        ):
            return value.uop
        if source_shape == target_shape:
            return value.uop
        try:
            expanded = value.expand(target_shape)
        except (AttributeError, TypeError, ValueError, RuntimeError):
            return value.uop
        return getattr(expanded, "uop", value.uop)

    def _rewrite_shape_descriptor(
        self,
        *,
        node: SplitTraceNode,
        shape_uop: Any,
    ) -> Any:
        """Rewrite an audited tinygrad shape descriptor for dynamic batch replay."""

        if self.graph.shape_program is None or self._shape_binding is None:
            return shape_uop
        captured_shape = tinygrad_shape_tuple(shape_uop)
        if captured_shape is None:
            raise SplitUnsupportedError(
                f"tinygrad dynamic-batch replay cannot inspect {node.label!r} shape literal.",
                context=self._context(node, "uninspectable dynamic shape literal"),
                code=SplitUnsupportedError.code,
            )
        replacement = self.graph.shape_program.rewrite(
            node.canonical_id,
            captured_shape,
            self._shape_binding,
        )
        if tuple(replacement) == captured_shape:
            return shape_uop
        try:
            return replace_tinygrad_shape_tuple(shape_uop, tuple(replacement))
        except ValueError as exc:
            raise SplitUnsupportedError(
                f"tinygrad dynamic-batch replay failed for {node.label!r}: {exc}",
                context=self._context(node, "dynamic shape rewrite failed"),
                code=SplitUnsupportedError.code,
            ) from exc

    def _rewrite_dynamic_uop_src(
        self,
        node: SplitTraceNode,
        src: list[Any],
        overlay: dict[str, Any],
    ) -> list[Any]:
        """Rewrite audited tinygrad shape literal branches for dynamic batch replay.

        tinygrad 0.13 represents ``SHRINK`` margins as a weak-int ``STACK`` in
        ``src[2]``.  It is not a normal output-shape descriptor, but its first
        dimension still contains the captured batch size and must be rewritten
        together with ``RESHAPE``/``EXPAND`` descriptors.
        """

        del overlay
        if self.graph.shape_program is None or self._shape_binding is None:
            return src
        rewritten = list(src)
        parent_by_position = dict(
            getattr(getattr(node, "target", None), "parent_arg_positions", ()) or ()
        )
        param_memo: dict[int, Any] = {}
        shape_memo: dict[int, Any] = {}
        for index, item in enumerate(src):
            parent_label = parent_by_position.get(index)
            parent = self.graph.node_for_label(parent_label) if parent_label is not None else None
            if parent is not None and self._is_parameter_lineage(parent):
                rewritten[index] = self._rewrite_parameter_expand_tree(
                    node, item, param_memo, shape_memo
                )
                continue
            rewritten[index] = self._rewrite_shape_uop_tree(node, item, shape_memo)
        return rewritten

    def _rewrite_parameter_expand_tree(
        self,
        node: SplitTraceNode,
        uop: Any,
        memo: dict[int, Any] | None = None,
        shape_memo: dict[int, Any] | None = None,
    ) -> Any:
        """Rewrite only broadcast extents inside a fixed model-state UOp branch."""

        seen = {} if memo is None else memo
        key = id(uop)
        if key in seen:
            return seen[key]
        src = tuple(getattr(uop, "src", ()) or ())
        if not src or not hasattr(uop, "replace"):
            seen[key] = uop
            return uop
        s_memo = {} if shape_memo is None else shape_memo
        ops = _tinygrad_ops()
        if getattr(uop, "op", None) is ops.EXPAND:
            rewritten_src = (
                self._rewrite_parameter_expand_tree(node, src[0], seen, s_memo),
                *(self._rewrite_shape_uop_tree(node, item, s_memo) for item in src[1:]),
            )
        else:
            rewritten_src = tuple(
                self._rewrite_parameter_expand_tree(node, item, seen, s_memo) for item in src
            )
        result = uop if rewritten_src == src else uop.replace(src=rewritten_src)
        seen[key] = result
        return result

    def _is_parameter_lineage(self, node: SplitTraceNode) -> bool:
        """Return whether one replay node derives exclusively from model state."""

        return node.canonical_id in self._param_lineage_ids

    def _is_constant_lineage(self, node: SplitTraceNode) -> bool:
        """Return whether one replay node derives exclusively from captured constants."""

        return node.canonical_id in self._const_lineage_ids

    def _rewrite_shape_uop_tree(
        self,
        node: SplitTraceNode,
        uop: Any,
        memo: dict[int, Any] | None = None,
    ) -> Any:
        """Apply exact shape recipes recursively inside a tinygrad UOp branch."""

        seen = {} if memo is None else memo
        key = id(uop)
        if key in seen:
            return seen[key]
        captured_shape = tinygrad_shape_tuple(uop)
        if captured_shape is not None:
            result = self._rewrite_shape_descriptor(node=node, shape_uop=uop)
            seen[key] = result
            return result
        rewritten_uop = uop
        arg = getattr(uop, "arg", None)
        if isinstance(arg, (tuple, list)) and self.graph.shape_program is not None:
            try:
                arg_shape = tuple(int(dim) for dim in arg)
            except (TypeError, ValueError):
                arg_shape = ()
            if arg_shape and self._shape_binding is not None:
                replacement = self.graph.shape_program.rewrite(
                    node.canonical_id,
                    arg_shape,
                    self._shape_binding,
                )
                if tuple(replacement) != arg_shape and hasattr(uop, "replace"):
                    rewritten_uop = uop.replace(arg=tuple(replacement))
        src = tuple(getattr(rewritten_uop, "src", ()) or ())
        if not src or not hasattr(rewritten_uop, "replace"):
            seen[key] = rewritten_uop
            return rewritten_uop
        rewritten_src = tuple(self._rewrite_shape_uop_tree(node, item, seen) for item in src)
        result = rewritten_uop if rewritten_src == src else rewritten_uop.replace(src=rewritten_src)
        seen[key] = result
        return result

    def _execute_buffer_uop(
        self,
        node: SplitTraceNode,
        capture: TinygradUOpCapture,
        *,
        preserve_autograd: bool,
        target_device: str | None,
    ) -> Any | None:
        """Bind a captured ``buffer`` UOp through live state or its saved payload."""

        for candidate in (
            self._live_buffer_value(node),
            getattr(node.op, "out", None),
            getattr(capture, "payload_snapshot", None),
        ):
            if candidate is not None and (
                candidate is getattr(capture, "payload_snapshot", None)
                or self._backend.is_tensor(candidate)
            ):
                bound = self._move_source_to_device(candidate, target_device)
                return bound if preserve_autograd else self._backend._realized_copy(bound)
        return None

    def _execute_uop(
        self,
        step: _TinygradStep,
        overlay: dict[str, Any],
        *,
        preserve_autograd: bool = False,
        target_device: str | None = None,
    ) -> Any:
        """Replay one captured tinygrad UOp using runtime parent values."""

        from tinygrad.uop import GroupOp

        node = step.node
        capture = node.target
        if not isinstance(capture, TinygradUOpCapture):
            raise SplitUnsupportedError(
                f"{node.label!r} has no tinygrad UOp capture.",
                context=self._context(node, "missing tinygrad UOp capture"),
                code=SplitUnsupportedError.code,
            )
        if node.op_type == "buffer":
            bound = self._execute_buffer_uop(
                node, capture, preserve_autograd=preserve_autograd, target_device=target_device
            )
            if bound is not None:
                return bound
        device_rewrites: dict[int, Any] = {}
        src = [
            _rewrite_tinygrad_uop_device(item, target_device, device_rewrites)
            for item in (getattr(capture.uop, "src", ()) or ())
        ]
        if not src and not step.parent_specs:
            return self._move_source_to_device(capture.payload_snapshot, target_device)
        # Shape recipes describe the captured literals, never a runtime
        # tensor's already-bound shape.  Rewrite before inserting replay
        # parents: otherwise a runtime shape such as (B, 1, 4) can match the
        # captured (1, 4) suffix and spuriously acquire a second batch axis.
        if self._dynamic_batch_rewrite_required:
            src = self._rewrite_dynamic_uop_src(node, src, overlay)
        replay_uop = capture.uop.replace(src=tuple(src))
        is_alu = capture.uop.op in GroupOp.ALU
        for pspec in step.parent_specs:
            pos = pspec.position
            if isinstance(pos, tuple):
                parent_value = self._resolve_parent_value(
                    pspec.parent_id, pspec.parent_label, node, overlay
                )
                replay_uop = _replace_uop_source_at_path(replay_uop, pos, parent_value.uop)
                continue
            if pos < 0 or pos >= len(src):
                raise SplitUnsupportedError(
                    f"{node.label!r} has invalid tinygrad parent arg position {pos!r}.",
                    context=self._context(node, "invalid parent position"),
                    code=SplitUnsupportedError.code,
                )
            if is_tinygrad_literal_uop(src[pos]):
                continue
            if pspec.const_lineage and not is_alu:
                # Keep the native lazy broadcast tree: a realized replay value
                # loses the EXPAND node needed to encode a new batch extent.
                continue
            parent_value = self._resolve_parent_value(
                pspec.parent_id, pspec.parent_label, node, overlay
            )
            if (
                preserve_autograd
                or self._has_symbolic_batch
                or _source_matches_payload(src[pos], parent_value)
            ):
                src[pos] = (
                    self._parameter_parent_uop(
                        node,
                        pspec.parent_node,
                        parent_value,
                    )
                    if pspec.parent_node is not None
                    else parent_value.uop
                )
                replay_uop = _replace_uop_source_at_path(replay_uop, pos, src[pos])
        try:
            replay_uop = _rewrite_tinygrad_uop_device(
                replay_uop,
                target_device,
                device_rewrites,
            )
            value = self._backend._tensor_from_uop(replay_uop)
            return value if preserve_autograd else self._backend._realized_copy(value)
        except Exception as exc:
            recipes = (
                ()
                if self.graph.shape_program is None
                else tuple(
                    recipe.captured
                    for recipe in self.graph.shape_program.recipes.get(node.canonical_id, ())
                )
            )
            raise SplitUnsupportedError(
                f"tinygrad split replay failed for {node.label!r}: {exc}; "
                f"shape_recipes={recipes!r}",
                context=self._context(node, "tinygrad UOp replay failed"),
                code=SplitUnsupportedError.code,
            ) from exc

    def _execute_nodes(
        self,
        overlay: dict[str, Any],
        *,
        preserve_autograd: bool = False,
        target_device: str | None = None,
    ) -> dict[str, Any]:
        """Execute this segment's precompiled steps and release dead values."""

        target_device = target_device or self._overlay_device(overlay)
        with preserve_caller_cuda_context():
            for step in self._blueprint.steps:
                nid = step.node.canonical_id
                if step.is_source:
                    if nid not in overlay:
                        overlay[nid] = self._source_value(
                            step.node,
                            preserve_autograd=preserve_autograd,
                            target_device=target_device,
                        )
                else:
                    overlay[nid] = self._execute_uop(
                        step,
                        overlay,
                        preserve_autograd=preserve_autograd,
                        target_device=target_device,
                    )
                for release_id in step.release_ids:
                    overlay.pop(release_id, None)
        return overlay


class TinygradGeneratedPrefix(_TinygradGeneratedSegmentBase):
    """Generated-eager tinygrad prefix segment."""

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
                "Runtime inputs do not match traced tinygrad tensor input count.",
                context=SplitErrorContext(
                    backend="tinygrad",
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
                backend="tinygrad",
                split_point=self.spec.boundary,
            )
            self.graph.shape_program.require_batch_resolvable(
                self._shape_binding.batch_size,
                self.node_ids,
                backend="tinygrad",
                split_point=self.spec.boundary,
            )
        runtime_batch_size = None if self._shape_binding is None else self._shape_binding.batch_size
        self._execute_nodes(overlay, preserve_autograd=not detach_boundary)
        boundary_tensors: dict[str, Any] = {}
        for key, node_id in self._blueprint.boundary_items:
            value = overlay[node_id]
            boundary_tensors[key] = (
                self._backend._realized_copy(value) if detach_boundary else value
            )
        return ReplayBoundary(
            backend="tinygrad",
            tensors=boundary_tensors,
            spec=self.plan.boundary_spec,
            metadata={
                "split_id": self.plan.split_id,
                "graph_shape_hash": self.graph.graph_shape_hash,
                "batch_symbol": self.spec.batch_symbol,
                "runtime_batch_size": runtime_batch_size,
                "shape_program_hash": (
                    None
                    if self.graph.shape_program is None
                    else self.graph.shape_program.fingerprint
                ),
                "device_policy": self.spec.device_policy,
                "supports_prefix_backward": not detach_boundary,
                "prefix_inputs": tuple(input_leaves) if not detach_boundary else (),
                "prefix_boundary_tensors": boundary_tensors if not detach_boundary else {},
            },
        )


class TinygradGeneratedSuffix(_TinygradGeneratedSegmentBase):
    """Generated-eager tinygrad suffix segment."""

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
                backend="tinygrad",
                split_point=self.spec.boundary,
            )
        preserve_autograd = bool(boundary.metadata.get("suffix_training_roots"))
        self._execute_nodes(
            overlay,
            preserve_autograd=preserve_autograd,
            target_device=self._overlay_device(overlay),
        )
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
        """Reconstruct the traced model output container or single/tuple value."""

        output_nodes = [self._node_by_id[node_id] for node_id in self.graph.output_node_ids]
        if not output_nodes:
            return overlay[next(reversed(overlay))] if overlay else None
        spec = next(
            (node.output_container_spec for node in output_nodes if node.output_container_spec),
            None,
        )
        if spec is not None:
            path_leaves = [
                (path, self._output_leaf(node, overlay))
                for node in output_nodes
                for path in (node.output_container_paths or (node.output_container_path,))
            ]
            try:
                return rebuild_container_from_spec(
                    spec, reorder_container_leaves(spec, path_leaves)
                )
            except ValueError as exc:
                raise SplitUnsupportedError(
                    "tinygrad output records do not match the recorded container specification.",
                    context=self._context(output_nodes[0], "invalid output container records"),
                    code=SplitUnsupportedError.code,
                ) from exc
        leaves = [self._output_leaf(node, overlay) for node in output_nodes]
        return leaves[0] if len(leaves) == 1 else tuple(leaves)


class TinygradSplitAdapter(SplitPolicyMixin):
    """tinygrad split backend adapter."""

    name = "tinygrad"
    supports_replay = True
    supports_training = True
    supports_boundary_cache = True
    supports_state_placement = False
    native_target_types = frozenset({"TinygradUOpCapture"})

    def __init__(self) -> None:
        """Create a tinygrad split adapter."""

        self._backend = TinygradBackend()

    def is_tensor(self, value: Any) -> bool:
        """Return whether ``value`` is a tinygrad tensor."""

        return isinstance(value, _tinygrad_tensor_type())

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
        """Return tinygrad gradient metadata when available."""

        if not self.is_tensor(value):
            return None
        return getattr(value, "requires_grad", None)

    def detach(self, value: Any) -> Any:
        """Detach tensor values when tinygrad exposes the method."""

        return value.detach() if hasattr(value, "detach") else value

    def clone(self, value: Any) -> Any:
        """Clone tensor values as realized tinygrad tensors."""

        if not self.is_tensor(value):
            return value
        return self._backend._realized_copy(value)

    def resize_batch(self, value: Any, axis: int, batch_size: int) -> Any:
        """Realize cyclic batch rows without retaining a large input view."""

        if not self.is_tensor(value):
            return value
        normalized_axis = axis if axis >= 0 else len(value.shape) + axis
        current = int(value.shape[normalized_axis])
        if current <= 0:
            raise SplitRequestError(
                "Cannot resize an empty batch axis.",
                code=SplitRequestError.code,
            )
        copies, remainder = divmod(batch_size, current)
        parts = [value] * copies
        if remainder:
            bounds = tuple(
                (0, remainder) if index == normalized_axis else None
                for index in range(len(value.shape))
            )
            parts.append(value.shrink(bounds))
        resized = parts[0].cat(*parts[1:], dim=normalized_axis) if len(parts) > 1 else parts[0]
        # A realized contiguous slice can still reference the original buffer;
        # clone severs that lineage so capture cannot include the rebatching ops.
        return resized.clone().realize()

    def to_device(self, value: Any, device: Any) -> Any:
        """Move tensor values to a tinygrad device when requested."""

        if not self.is_tensor(value) or device is None:
            return value
        if not hasattr(value, "to"):
            return value
        detach = getattr(value, "detach", None)
        source = detach() if callable(detach) else value
        moved = source.to(str(device))
        realize = getattr(moved, "realize", None)
        return realize() if callable(realize) else moved

    def collate(self, values: list[Any]) -> Any:
        """Stack tinygrad tensor values."""

        Tensor = _tinygrad_tensor_type()
        if values and isinstance(values[0], Tensor):
            return Tensor.stack(*values)
        return list(values)

    def zeros_like(self, value: Any) -> Any:
        """Return zeros like a tensor."""

        return value.zeros_like()

    def allclose(self, left: Any, right: Any, *, atol: float, rtol: float) -> bool:
        """Return whether two tensors are numerically close."""

        if not (self.is_tensor(left) and self.is_tensor(right)):
            return left == right
        left_payload = self._backend._realized_copy(left).tolist()
        right_payload = self._backend._realized_copy(right).tolist()
        return _nested_close(left_payload, right_payload, atol=atol, rtol=rtol)

    def build_segments(
        self,
        graph: SplitTraceGraph,
        plan: SplitPlan,
        spec: SplitRequest,
    ) -> SegmentBundle:
        """Build tinygrad UOp replay prefix/suffix segments."""

        prefix = TinygradGeneratedPrefix(
            graph=graph,
            plan=plan,
            spec=spec,
            node_ids=plan.prefix_node_ids,
        )
        suffix = TinygradGeneratedSuffix(
            graph=graph,
            plan=plan,
            spec=spec,
            node_ids=plan.suffix_node_ids,
        )
        training_prefix = TinygradGeneratedPrefix(
            graph=graph,
            plan=plan,
            spec=spec,
            node_ids=plan.prefix_node_ids,
        )
        return SegmentBundle(prefix=prefix, training_prefix=training_prefix, suffix=suffix)


def _nested_close(left: Any, right: Any, *, atol: float, rtol: float) -> bool:
    """Return whether nested scalar payloads are numerically close."""

    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _nested_close(l_item, r_item, atol=atol, rtol=rtol)
            for l_item, r_item in zip(left, right, strict=True)
        )
    return abs(float(left) - float(right)) <= atol + rtol * abs(float(right))


__all__ = (
    "TinygradGeneratedPrefix",
    "TinygradGeneratedSuffix",
    "TinygradSplitAdapter",
)
