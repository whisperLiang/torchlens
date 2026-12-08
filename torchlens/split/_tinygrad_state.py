"""Isolate model-owned tinygrad state during split's internal forwards."""

from __future__ import annotations

import ctypes
import sys
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from ..backends.registry import TINYGRAD_BACKEND_NAME
from ._state_snapshot import PythonStateSnapshot
from ._torch_liveness import release_schedule, segment_retained_ids
from .frontier import boundary_key_for_node
from .graph import SplitTraceGraph, SplitTraceNode
from .planner import SplitPlan


@contextmanager
def preserve_caller_cuda_context() -> Iterator[None]:
    """Restore any initialized PyTorch CUDA driver context altered inside the scope."""

    if sys.platform == "darwin" or "torch" not in sys.modules:
        yield
        return
    torch_mod = sys.modules["torch"]
    if not torch_mod.cuda.is_initialized():
        yield
        return
    try:
        driver = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
        driver.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        driver.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        driver.cuCtxGetCurrent.restype = ctypes.c_int
        driver.cuCtxSetCurrent.restype = ctypes.c_int
    except (OSError, AttributeError):
        yield
        return
    prev_ctx = ctypes.c_void_p()
    if driver.cuCtxGetCurrent(ctypes.byref(prev_ctx)) != 0 or not prev_ctx.value:
        yield
        return
    try:
        yield
    finally:
        curr_ctx = ctypes.c_void_p()
        if driver.cuCtxGetCurrent(ctypes.byref(curr_ctx)) == 0 and curr_ctx.value != prev_ctx.value:
            driver.cuCtxSetCurrent(prev_ctx)


@contextmanager
def tinygrad_capture_state(model: Any) -> Iterator[None]:
    """Restore reachable model attributes and isolate mutable tensor storage.

    Parameters
    ----------
    model
        Callable object, bound method, or Python function whose referenced
        globals, closure cells, and defaults may own tinygrad model state.

    Yields
    ------
    None
        An internal capture scope with private, alias-preserving state buffers.

    Notes
    -----
    Copying a Python function returns the same function and does not isolate
    its model. In particular, a canonical B=1 capture must not leave a newly
    initialized batch-shaped cache for the subsequent B=2 witness. Existing
    cache attributes are retained, never guessed or reset by name.
    """

    from tinygrad import Tensor

    tensors: list[tuple[Any, Any, Any, Any]] = []

    def visit_tensor(value: Any, visit: Callable[[Any], None]) -> bool:
        """Retain native handles and discover tensor-owned gradient state."""

        if not isinstance(value, Tensor):
            return False
        tensors.append((value, value.uop, value.grad, value.is_param))
        visit(value.grad)
        return True

    state = PythonStateSnapshot(visit_tensor, preserve_tl=True)
    state.visit(model)
    with preserve_caller_cuda_context():
        try:
            # Raw STORE can mutate storage without replacing the Tensor's UOp.
            # Captures keep private buffers; original handles are restored below.
            _isolate_buffers(tensors)
            yield
        finally:
            for tensor, uop, grad, is_param in tensors:
                tensor.uop, tensor.grad, tensor.is_param = uop, grad, is_param
            state.restore()


def _isolate_buffers(tensors: list[tuple[Any, Any, Any, Any]]) -> None:
    """Give reachable tinygrad tensors private, alias-preserving native buffers."""

    from tinygrad import Tensor
    from tinygrad.uop.ops import Ops, UOp

    replacements: dict[Any, Any] = {}
    private_buffers: dict[int, Any] = {}
    for _tensor, uop, _grad, _is_param in tensors:
        for node in uop.toposort():
            if node.op is not Ops.BUFFER or node in replacements:
                continue
            buffer = node.buffer
            if id(buffer) not in private_buffers:
                if buffer.is_allocated():
                    private_buffers[id(buffer)] = Tensor(node).clone().realize().uop
                else:
                    private_buffers[id(buffer)] = UOp.new_buffer(node.device, node.size, node.dtype)
            replacements[node] = private_buffers[id(buffer)]
    for tensor, uop, _grad, _is_param in tensors:
        if replacements:
            tensor.uop = uop.substitute(replacements)


_RNG_UOP_NAMES = frozenset({"THREEFRY", "RANDOM"})


def is_tinygrad_literal_uop(uop: Any) -> bool:
    """Return whether ``uop`` is a literal branch that should not be parent-swapped."""

    from tinygrad.uop.ops import Ops

    return getattr(uop, "op", None) in {Ops.CONST, Ops.STACK}


def _is_tinygrad_shape_uop(uop: Any) -> bool:
    """Return whether ``uop`` is a tinygrad shape descriptor node."""

    from tinygrad.uop.ops import Ops

    return getattr(uop, "op", None) in {Ops.STACK, Ops.CONST} and "weakint" in str(
        getattr(uop, "dtype", None)
    )


def tinygrad_shape_tuple(uop: Any) -> tuple[int, ...] | None:
    """Convert a tinygrad shape descriptor UOp into a concrete shape tuple."""

    if not _is_tinygrad_shape_uop(uop):
        return None
    from tinygrad.uop.ops import Ops

    if getattr(uop, "op", None) is Ops.CONST:
        try:
            count = int(getattr(getattr(uop, "dtype", None), "count", 1))
            return (int(getattr(uop, "arg")),) * count
        except (TypeError, ValueError, OverflowError):
            return None
    if getattr(uop, "op", None) is Ops.STACK:
        dims: list[int] = []
        for source in getattr(uop, "src", ()) or ():
            item = tinygrad_shape_tuple(source)
            if item is None or len(item) != 1:
                return None
            dims.append(item[0])
        return tuple(dims)
    return None


def replace_tinygrad_shape_tuple(uop: Any, shape: tuple[int, ...]) -> Any:
    """Return ``uop`` with the same shape descriptor structure and new dims."""

    from tinygrad.uop.ops import Ops

    if getattr(uop, "op", None) is Ops.CONST:
        count = int(getattr(getattr(uop, "dtype", None), "count", 1))
        if len(shape) != count:
            raise ValueError("CONST shape descriptor rank changed during dynamic batch rewrite.")
        if len(set(shape)) == 1:
            return uop.replace(arg=int(shape[0]))
        return type(uop).const(uop.dtype, shape)
    if getattr(uop, "op", None) is Ops.STACK:
        src = tuple(getattr(uop, "src", ()) or ())
        if len(src) != len(shape):
            raise ValueError("STACK shape descriptor rank changed during dynamic batch rewrite.")
        return uop.replace(
            src=tuple(
                replace_tinygrad_shape_tuple(item, (dim,))
                for item, dim in zip(src, shape, strict=True)
            )
        )
    raise ValueError("Unsupported tinygrad shape descriptor.")


def _collect_tinygrad_tensors(model: Any) -> list[Any]:
    """Collect reachable tinygrad Tensor handles on ``model`` without side effects."""

    from tinygrad import Tensor

    tensors: list[Any] = []

    def visit_tensor(value: Any, visit: Callable[[Any], None]) -> bool:
        """Record tensor handles and recurse into their gradient tensors."""

        if not isinstance(value, Tensor):
            return False
        tensors.append(value)
        visit(value.grad)
        return True

    PythonStateSnapshot(visit_tensor, preserve_tl=True).visit(model)
    return tensors


def realize_preexisting_tinygrad_rng_state(model: Any) -> None:
    """Realize lazy RNG-backed model weights before B=1/B=2 state snapshots."""

    from tinygrad import Tensor

    rng_tensors = [
        tensor
        for tensor in _collect_tinygrad_tensors(model)
        if any(
            getattr(getattr(uop_node, "op", None), "name", None) in _RNG_UOP_NAMES
            for uop_node in tensor.uop.toposort()
        )
    ]
    if rng_tensors:
        with preserve_caller_cuda_context():
            Tensor.realize(*rng_tensors)


def register_tinygrad_probe_tensors(model: Any) -> None:
    """Register deepcopied tinygrad tensors into ``tinygrad.tensor.all_tensors``."""

    import tinygrad.tensor as tg_tensor

    all_tensors = getattr(tg_tensor, "all_tensors", None)
    if not isinstance(all_tensors, dict):
        return
    for tensor in _collect_tinygrad_tensors(model):
        ref = weakref.ref(tensor)
        if ref not in all_tensors:
            all_tensors[ref] = None


def _is_tinygrad_state_leaf(node: SplitTraceNode) -> bool:
    """Return whether ``node`` is an explicit model-state or buffer leaf."""

    tinygrad_buffer = node.backend == TINYGRAD_BACKEND_NAME and node.op_type.lower() == "buffer"
    return bool(node.is_param_source or node.is_buffer or node.param_refs or tinygrad_buffer)


def _compute_lineage_set(graph: SplitTraceGraph, *, include_params: bool) -> frozenset[str]:
    """Compute linear-time memoized parameter or constant lineage over ``graph``."""

    memo: dict[str, bool] = {}
    visiting: set[str] = set()
    for root in graph.nodes:
        if root.canonical_id in memo:
            continue
        stack: list[tuple[SplitTraceNode, bool]] = [(root, False)]
        while stack:
            node, expanded = stack.pop()
            nid = node.canonical_id
            if nid in memo:
                continue
            if expanded:
                visiting.discard(nid)
                parents = [
                    parent
                    for label in node.parents
                    if (parent := graph.node_for_label(label)) is not None
                ]
                memo[nid] = bool(parents) and all(
                    memo.get(parent.canonical_id, False) for parent in parents
                )
                continue
            if _is_tinygrad_state_leaf(node):
                memo[nid] = include_params
                continue
            if node.is_input or not node.parents:
                memo[nid] = not node.is_input
                continue
            visiting.add(nid)
            stack.append((node, True))
            for label in reversed(node.parents):
                parent = graph.node_for_label(label)
                if parent is None:
                    continue
                pid = parent.canonical_id
                if pid not in memo and pid not in visiting:
                    stack.append((parent, False))
    return frozenset(nid for nid, flag in memo.items() if flag)


def tinygrad_lineage_sets(graph: SplitTraceGraph) -> tuple[frozenset[str], frozenset[str]]:
    """Return cached ``(param_lineage_ids, const_lineage_ids)`` for ``graph``."""

    return graph._segment_blueprint(
        ("tinygrad", "lineage"),
        lambda: (
            _compute_lineage_set(graph, include_params=True),
            _compute_lineage_set(graph, include_params=False),
        ),
    )


@dataclass(frozen=True, slots=True)
class _TinygradParentSpec:
    """Pre-resolved parent binding for one tinygrad UOp operand position."""

    position: int | tuple[int, ...]
    parent_label: str
    parent_id: str | None
    parent_node: SplitTraceNode | None
    const_lineage: bool


@dataclass(frozen=True, slots=True)
class _TinygradStep:
    """Compiled execution step for one tinygrad segment node."""

    node: SplitTraceNode
    is_source: bool
    has_shape_recipe: bool
    parent_specs: tuple[_TinygradParentSpec, ...]
    release_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _TinygradSegmentBlueprint:
    """Cached tinygrad replay schedule, lineage sets, and boundary layout."""

    steps: tuple[_TinygradStep, ...]
    boundary_items: tuple[tuple[str, str], ...]
    param_lineage_ids: frozenset[str]
    const_lineage_ids: frozenset[str]


def _step_parent_specs(
    graph: SplitTraceGraph,
    node: SplitTraceNode,
    const_ids: frozenset[str],
) -> tuple[_TinygradParentSpec, ...]:
    """Pre-resolve captured ``parent_arg_positions`` against ``graph``."""

    positions = getattr(node.target, "parent_arg_positions", ()) or ()
    specs: list[_TinygradParentSpec] = []
    for position, parent_label in positions:
        parent_id = graph.parent_id_for_alias(node, parent_label)
        parent_node = graph.node_for_label(parent_label)
        specs.append(
            _TinygradParentSpec(
                position=position,
                parent_label=parent_label,
                parent_id=parent_id,
                parent_node=parent_node,
                const_lineage=parent_node is not None and parent_node.canonical_id in const_ids,
            )
        )
    return tuple(specs)


def build_tinygrad_blueprint(
    graph: SplitTraceGraph,
    plan: SplitPlan,
    node_ids: frozenset[str],
    *,
    is_suffix: bool,
) -> _TinygradSegmentBlueprint:
    """Compile and cache tinygrad execution steps and last-use releases."""

    retained = segment_retained_ids(graph, plan, is_suffix=is_suffix)

    def _compile() -> _TinygradSegmentBlueprint:
        param_ids, const_ids = tinygrad_lineage_sets(graph)
        releases = release_schedule(graph, node_ids, retained)
        recipes = None if graph.shape_program is None else graph.shape_program.recipes
        steps: list[_TinygradStep] = []
        for node in graph.nodes:
            nid = node.canonical_id
            if nid not in node_ids or node.is_input or (node.is_output and node.target is None):
                continue
            is_source = node.target is None and not node.parents and not node.is_output
            parent_specs = () if is_source else _step_parent_specs(graph, node, const_ids)
            steps.append(
                _TinygradStep(
                    node=node,
                    is_source=is_source,
                    has_shape_recipe=bool(recipes and nid in recipes),
                    parent_specs=parent_specs,
                    release_ids=releases.get(nid, ()),
                )
            )
        boundary_items = (
            ()
            if plan is None
            else tuple(
                (
                    boundary_key_for_node(nid, graph.node_by_id[nid].output_container_path),
                    nid,
                )
                for nid in plan.boundary_node_ids
            )
        )
        return _TinygradSegmentBlueprint(
            steps=tuple(steps),
            boundary_items=boundary_items,
            param_lineage_ids=param_ids,
            const_lineage_ids=const_ids,
        )

    return graph._segment_blueprint(("tinygrad", is_suffix, node_ids, retained), _compile)
