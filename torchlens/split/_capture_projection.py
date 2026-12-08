"""Project upstream capture records into the existing Split Runtime contracts.

This is the sole record-schema boundary. It reads the upstream physical slots
and grouped facts once; executors retain only the data they actually consume.
It neither emulates a Trace nor captures or executes model code.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import TYPE_CHECKING, Any

from .._ir.container import (
    ContainerSpec,
    DataclassField,
    DictKey,
    HFKey,
    NamedField,
    TupleIndex,
)
from .._utils.collections import _path_component_key

if TYPE_CHECKING:
    from .._data_classes.op import Op
    from .._data_classes.trace import Trace
    from .graph import ReplaySourcePolicy, SplitTraceNode


@dataclass(frozen=True, slots=True)
class _CapturedOp:
    """Execution facts retained independently of the upstream Op facade."""

    _label_raw: str | None
    address: str | None
    func_rng_states: dict[str, Any] | None
    func_autocast_state: dict[str, Any] | None
    multi_output_index: Any
    is_inplace: bool
    out: Any
    device_ref: Any
    parent_arg_positions: Any
    saved_args: Any
    saved_kwargs: Any


def capture_batch_size(trace: Trace) -> int | None:
    """Infer the capture batch from the complete upstream boundary row sequence."""

    outputs = set(trace.output_layers)
    output_dims = {int(op.shape[0]) for op in trace._layer_list if op.label in outputs and op.shape}
    inputs = [
        int(op.shape[0]) for op in trace._layer_list if op._slot("is_input", False) and op.shape
    ]
    return next((dim for dim in inputs if dim in output_dims), inputs[0] if inputs else None)


def _capture_execution_state(op: Op) -> _CapturedOp:
    """Read the retained execution subset through one upstream call view."""

    call = op.call
    slot = op._slot
    return _CapturedOp(
        _label_raw=op._label_raw,
        address=op.buffer_address,
        func_rng_states=call.rng_states,
        func_autocast_state=call.autocast_state,
        multi_output_index=slot("multi_output_index"),
        is_inplace=bool(slot("is_inplace", False)),
        out=slot("out"),
        device_ref=slot("device_ref"),
        parent_arg_positions=call.parent_arg_positions,
        saved_args=call.saved_args,
        saved_kwargs=call.saved_kwargs,
    )


def project_op(op: Op, *, backend: str, traced_batch_size: int | None) -> SplitTraceNode:
    """Normalize one captured Op, preserving native-call and state identities."""

    from .graph import SplitTraceNode
    from .shape import symbolic_shape_from_tensor_ref

    slot, call, cost = op._slot, op.call, op.cost
    shape = None if op.shape is None else tuple(int(dim) for dim in op.shape)
    parents, params = tuple(op.parents), tuple(op.params)
    is_buffer = bool(op.graph.is_buffer)
    is_param_source = bool(slot("input_was_parameter", False))
    stack, address = op.module_context.call_stack, op.buffer_address
    module_path = address or (str(stack[-1]).rsplit(":", 1)[0] if stack else None)
    state = _capture_execution_state(op)
    forward_flops, backward_flops = cost.flops_forward, cost.flops_backward
    policy: ReplaySourcePolicy = "constant"
    if params:
        policy = "live_param"
    elif is_param_source:
        policy = "live_param_derived"
    elif shape and traced_batch_size is not None:
        policy = "batch_dynamic_constant"
    return SplitTraceNode(
        label=op.label,
        raw_label=op._label_raw,
        canonical_id=f"v:{op.raw_index}",
        backend=backend,
        raw_index=op.raw_index,
        op_type=op.type,
        target=slot("func"),
        func_call_id=call.call_id,
        args_template=call.args_template,
        kwargs_template=call.kwargs_template,
        parents=parents,
        children=tuple(op.children),
        output_ref=slot("out_ref"),
        module_path=module_path,
        output_shape=shape,
        symbolic_output_shape=symbolic_shape_from_tensor_ref(shape),
        dtype=None if op.dtype is None else str(op.dtype),
        requires_grad=getattr(state.out, "requires_grad", None),
        output_container_path=tuple(slot("container_path", ()) or ()),
        output_container_spec=slot("container_spec"),
        is_input=bool(slot("is_input", False)),
        is_output=bool(slot("is_output", False)),
        is_buffer=is_buffer,
        is_buffer_only_source=is_buffer and not parents and op.buffer_write_kind is None,
        is_param_source=is_param_source,
        param_refs=params,
        replay_source_policy=policy,
        op=state,
        cost_name=op.func_name,
        cost_param_shapes=tuple(tuple(s) for s in (slot("param_shapes", ()) or ())),
        captured_forward_flops=None if forward_flops is None else int(forward_flops),
        captured_backward_flops=None if backward_flops is None else int(backward_flops),
    )


def _captures_by_raw_label(captures: Iterable[Any]) -> dict[str, Any]:
    """Index native captures that carry an upstream raw operation label."""

    return {
        str(label): capture
        for capture in captures
        if (label := getattr(capture, "label_raw", None)) is not None
    }


def _attach_capture_targets(
    nodes: list[SplitTraceNode], captures: dict[str, Any]
) -> list[SplitTraceNode]:
    """Attach each sidecar to the projected nodes with its raw operation label."""

    if not captures:
        return nodes
    updated = []
    for node in nodes:
        label = str(getattr(node.op, "_label_raw", node.raw_label or ""))
        capture = captures.get(label)
        updated.append(replace(node, target=capture) if capture is not None else node)
    return updated


def _leaf_paths(spec: ContainerSpec, prefix: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    """Enumerate the upstream container's leaf slots in reconstruction order."""

    if spec.kind in {"literal", "opaque"}:
        return []
    children = dict(spec.child_specs)
    components: Sequence[Any]
    if spec.kind in {"tuple", "list"}:
        components = [TupleIndex(index) for index in range(spec.length or 0)]
    elif spec.kind in {"dict", "hf_model_output"}:
        factory = DictKey if spec.kind == "dict" else HFKey
        components = [factory(key) for key in spec.keys]
    elif spec.kind in {"namedtuple", "dataclass", "distribution"}:
        field = DataclassField if spec.kind == "dataclass" else NamedField
        components = [field(name) for name in spec.fields]
    elif spec.kind == "registered":
        components = [component for component, _child in spec.child_specs]
    else:
        raise ValueError(f"Unsupported output container kind {spec.kind!r}.")
    result: list[tuple[Any, ...]] = []
    for component in components:
        path = (*prefix, _path_component_key(component))
        child = children.get(component)
        result.extend([path] if child is None else _leaf_paths(child, path))
    return result


def reorder_container_leaves(
    spec: ContainerSpec, leaves: Sequence[tuple[tuple[Any, ...], Any]]
) -> list[Any]:
    """Order split outputs by upstream container slots and refuse mismatched paths."""

    values = {
        tuple(_path_component_key(component) for component in path): value for path, value in leaves
    }
    expected = _leaf_paths(spec)
    if len(values) != len(leaves) or len(values) != len(expected) or set(values) != set(expected):
        raise ValueError(
            f"ContainerSpec leaf paths do not match captured output paths: "
            f"expected={expected!r}, actual={tuple(values)!r}."
        )
    return [values[path] for path in expected]


def _paddle_capture_parameter_refs(capture: Any, params_by_id: dict[int, Any]) -> tuple[Any, ...]:
    """Return exactly the native parameters consumed by this captured Paddle call.

    Parameters
    ----------
    capture
        Session-only Paddle operation capture with live unlabeled tensor operands.
    params_by_id
        Native parameter records indexed by their live handle's identity.

    Returns
    -------
    tuple[Any, ...]
        Unique consumed parameter records in argument order.
    """

    consumed = {
        id(value): params_by_id[id(value)]
        for value in capture.param_inputs.values()
        if id(value) in params_by_id
    }
    return tuple(consumed.values())


def paddle_call_metadata(
    capture: Any,
) -> tuple[tuple[Any, ...], dict[str, Any], tuple[tuple[Any, ...], ...]]:
    """Bind the Paddle call's attested state operands and native output paths.

    Parameters
    ----------
    capture
        Upstream runtime call record with path-addressed ``param_inputs``.

    Returns
    -------
    tuple
        Detached argument containers and the emitted native tensor-output paths.
        Unlabeled parameter slots retain their attested live handles. Unattested
        slots stay unresolved. Model-output occurrence paths are independent:
        upstream output marking can rebind the producing Op's container path.
    """

    sources = {**capture.buffer_inputs, **capture.param_inputs}

    def bind(value: Any, path: tuple[Any, ...]) -> Any:
        """Project one template occurrence using its recorded native operand path."""

        if isinstance(value, dict) and value.get("kind") == "tensor":
            result = dict(value)
            if (result.get("label") is None and path in sources) or path in capture.buffer_inputs:
                result["value"] = sources[path]
            return result
        if isinstance(value, tuple):
            return tuple(bind(child, (*path, index)) for index, child in enumerate(value))
        if isinstance(value, list):
            return [bind(child, (*path, index)) for index, child in enumerate(value)]
        if isinstance(value, dict):
            return {key: bind(child, (*path, key)) for key, child in value.items()}
        return value

    aliases = {tuple(annotation["output_path"]) for annotation in capture.alias_annotations}
    return (
        bind(capture.args_template, ("args",)),
        bind(capture.kwargs_template, ("kwargs",)),
        tuple(tuple(path) for path in capture.output_leaf_paths if tuple(path) not in aliases),
    )


def _node_aliases_for(node: SplitTraceNode) -> tuple[str | None, ...]:
    """Return all identifier spellings matching ``node``."""
    layer, separator, pass_index = node.label.rpartition(":")
    return (
        node.canonical_id,
        node.label,
        node.raw_label,
        layer if separator and pass_index.isdigit() else None,
    )


def _is_backend_output_tensor(value: Any, backend: str) -> bool:
    """Return whether ``value`` is a live leaf tensor for ``backend``."""
    if backend == "jax":
        mod = type(value).__module__
        return (
            hasattr(value, "shape")
            and hasattr(value, "dtype")
            and (mod.startswith(("jax", "jaxlib")) or "Array" in type(value).__name__)
        )
    from tinygrad import Tensor

    return isinstance(value, Tensor)


def _inspect_returned_container(
    value: Any,
    is_tensor: Callable[[Any], bool],
    prefix: tuple[Any, ...] = (),
) -> tuple[ContainerSpec | None, list[tuple[tuple[Any, ...], Any]]]:
    """Build ContainerSpec and ordered ``(raw_path, leaf)`` slots from a returned value."""
    if is_tensor(value):
        return None, [(prefix, value)]
    t = type(value)
    entries: list[tuple[Any, Any]]
    if t in (list, tuple) and not hasattr(t, "_fields"):
        kind: Any = "list" if t is list else "tuple"
        entries = [(TupleIndex(i), item) for i, item in enumerate(value)]
        kw: dict[str, Any] = {"length": len(value)}
    elif hasattr(t, "_fields") and isinstance(value, tuple):
        kind = "namedtuple"
        fnames = tuple(t._fields)
        entries = [(NamedField(n), getattr(value, n)) for n in fnames]
        kw = {"fields": fnames, "type_module": t.__module__, "type_qualname": t.__qualname__}
    elif is_dataclass(value) and not isinstance(value, type):
        kind = "dataclass"
        fnames = tuple(f.name for f in fields(value))
        entries = [(DataclassField(n), getattr(value, n)) for n in fnames]
        kw = {"fields": fnames, "type_module": t.__module__, "type_qualname": t.__qualname__}
    elif isinstance(value, dict):
        kind = "dict"
        entries = [(DictKey(k), v) for k, v in value.items()]
        kw = {"keys": tuple(value)}
        if t is not dict:
            kw.update(type_module=t.__module__, type_qualname=t.__qualname__)
    else:
        return ContainerSpec(kind="literal", literal_value=value), []
    children, leaves = [], []
    for comp, item in entries:
        child_spec, child_leaves = _inspect_returned_container(
            item, is_tensor, (*prefix, _path_component_key(comp))
        )
        if child_spec is not None:
            children.append((comp, child_spec))
        leaves.extend(child_leaves)
    return ContainerSpec(kind=kind, child_specs=tuple(children), **kw), leaves


def _apply_returned_container_specs(
    nodes: list[SplitTraceNode],
    trace: Any,
    spec: ContainerSpec,
    leaf_entries: list[tuple[tuple[Any, ...], Any]],
    *,
    backend: str,
) -> list[SplitTraceNode]:
    """Map returned container leaf paths onto graph nodes, preserving aliases."""
    id_to_paths: dict[int, list[tuple[Any, ...]]] = {}
    for path, leaf in leaf_entries:
        id_to_paths.setdefault(id(leaf), []).append(path)
    path_to_paths = {
        tuple(_path_component_key(comp) for comp in path): id_to_paths[id(leaf)]
        for path, leaf in leaf_entries
    }
    alias_to_paths: dict[str, list[tuple[Any, ...]]] = {}
    output_layers = tuple(getattr(trace, "output_layers", ()) or ())
    if len(output_layers) == len(leaf_entries):
        for label, (path, _leaf) in zip(output_layers, leaf_entries, strict=True):
            alias_to_paths.setdefault(str(label), []).append(path)
    updated: list[SplitTraceNode] = []
    for node in nodes:
        out_id = id(getattr(node.op, "out", None))
        matched = id_to_paths.get(out_id)
        if not matched:
            matched = next(
                (alias_to_paths[a] for a in _node_aliases_for(node) if a in alias_to_paths),
                None,
            )
        if not matched and node.output_container_path:
            norm_path = tuple(_path_component_key(comp) for comp in node.output_container_path)
            matched = path_to_paths.get(norm_path)
        if not matched:
            updated.append(node)
            continue
        keep_spec = node.output_container_spec if backend == "jax" else None
        updated.append(
            replace(
                node,
                output_container_path=matched[0],
                output_container_paths=tuple(matched),
                output_container_spec=keep_spec or spec,
            )
        )
    return updated


def attach_returned_output_containers(
    trace: Any, nodes: list[SplitTraceNode], *, backend: str
) -> list[SplitTraceNode]:
    """Attach occurrence paths and returned container specs onto split graph nodes."""
    if backend in {"paddle", "mlx", "tf", "tensorflow"}:
        paths_by_label: dict[str, list[tuple[Any, ...]]] = {}
        root = trace.modules["self"].calls[0]
        for label, path in zip(trace.output_layers, root.output_paths, strict=True):
            paths_by_label.setdefault(label, []).append(tuple(path))
        return [
            replace(
                node,
                output_container_paths=tuple(
                    next(
                        (paths_by_label[a] for a in _node_aliases_for(node) if a in paths_by_label),
                        (),
                    )
                ),
            )
            for node in nodes
        ]
    slot = getattr(trace, "_output_slot", None)
    if (
        backend not in {"jax", "tinygrad"}
        or slot is None
        or getattr(slot, "status", None) != "returned"
    ):
        return nodes
    spec, leaf_entries = _inspect_returned_container(
        slot.value, lambda v: _is_backend_output_tensor(v, backend)
    )
    if spec is None or not leaf_entries:
        return nodes
    return _apply_returned_container_specs(nodes, trace, spec, leaf_entries, backend=backend)
