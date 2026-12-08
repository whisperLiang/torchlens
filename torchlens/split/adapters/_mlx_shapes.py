"""Rewrite only native MLX shape operands, preserving scalar values and axes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ...backends.mlx.validation import MLXOpCapture
from .._torch_liveness import release_schedule, segment_retained_ids
from ..frontier import boundary_key_for_node

if TYPE_CHECKING:
    from ..graph import SplitTraceGraph, SplitTraceNode
    from ..planner import SplitPlan

_SHAPE_ARGUMENTS = {
    "reshape": (1, "shape"),
    "random_uniform": (2, "shape"),
    "random_normal": (0, "shape"),
    "random_bernoulli": (1, "shape"),
    "random_randint": (2, "shape"),
    "random_categorical": (2, "shape"),
    "random_truncated_normal": (2, "shape"),
    "random_gumbel": (0, "shape"),
    "random_laplace": (0, "shape"),
    "random_logistic": (0, "shape"),
    "random_multivariate_normal": (2, "shape"),
}


def mlx_shape_templates(capture: Any, node_id: str, program: Any, binding: Any) -> tuple[Any, Any]:
    """Evaluate a declared shape operand using the graph's symbolic batch recipes.

    Parameters
    ----------
    capture
        Live native call template.
    node_id
        Canonical value identifier owning this shape recipe.
    program, binding
        Optional compiled shape program and its runtime batch binding.
    """

    args, kwargs = tuple(capture.args), dict(capture.kwargs)
    shape_arg = _SHAPE_ARGUMENTS.get(capture.op_name)
    if program is None or binding is None or shape_arg is None:
        return args, kwargs
    index, name = shape_arg
    if len(args) > index:
        args = (*args[:index], program.rewrite(node_id, args[index], binding), *args[index + 1 :])
    elif name in kwargs:
        kwargs[name] = program.rewrite(node_id, kwargs[name], binding)
    return args, kwargs


@dataclass(frozen=True, slots=True)
class _MlxStep:
    """Precompiled MLX execution step and release set."""

    node: SplitTraceNode
    is_source: bool
    has_shape_recipe: bool
    is_mlx_core: bool
    has_rng: bool
    output_node_ids: tuple[str | None, ...]
    release_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _MlxSegmentBlueprint:
    """Immutable schedule, frontier bindings, and release plan for an MLX segment."""

    steps: tuple[_MlxStep, ...]
    boundary_items: tuple[tuple[str, str], ...]


def build_mlx_blueprint(
    graph: SplitTraceGraph,
    plan: SplitPlan,
    node_ids: frozenset[str],
    *,
    is_suffix: bool,
) -> _MlxSegmentBlueprint:
    """Pre-deduplicate MLX native calls and compute last-use releases."""
    retained = segment_retained_ids(graph, plan, is_suffix=is_suffix)
    releases = release_schedule(graph, node_ids, retained)
    aliases = graph.node_id_by_alias
    recipes = graph.shape_program.recipes if graph.shape_program is not None else {}
    executed: set[str] = set()
    steps: list[_MlxStep] = []
    for node in graph.nodes:
        nid = node.canonical_id
        if nid not in node_ids or node.is_input:
            continue
        if node.target is None and not node.parents and not node.is_output:
            steps.append(_MlxStep(node, True, False, False, False, (), releases.get(nid, ())))
            continue
        if node.is_output and node.target is None:
            continue
        capture = node.target
        if not isinstance(capture, MLXOpCapture) or not capture.labels_raw:
            steps.append(_MlxStep(node, False, False, False, False, (), releases.get(nid, ())))
            continue
        call_id = capture.labels_raw[0]
        if call_id in executed:
            continue
        executed.add(call_id)
        out_ids = tuple(
            mapped if (mapped := aliases.get(label)) in node_ids else None
            for label in capture.labels_raw
        )
        steps.append(
            _MlxStep(
                node=node,
                is_source=False,
                has_shape_recipe=nid in recipes or capture.op_name in _SHAPE_ARGUMENTS,
                is_mlx_core=str(getattr(capture.func, "__module__", "")).startswith("mlx.core"),
                has_rng=capture.rng_state is not None,
                output_node_ids=out_ids,
                release_ids=releases.get(nid, ()),
            )
        )
    b_items = tuple(
        (boundary_key_for_node(nid, graph.node_by_id[nid].output_container_path), nid)
        for nid in plan.boundary_node_ids
    )
    return _MlxSegmentBlueprint(steps=tuple(steps), boundary_items=b_items)


__all__ = ("_MlxSegmentBlueprint", "_MlxStep", "build_mlx_blueprint", "mlx_shape_templates")
