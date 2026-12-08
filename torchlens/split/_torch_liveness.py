"""Last-use schedules for generated-eager Torch split segments."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from .graph import SplitTraceGraph, iter_replay_value_refs


def _paddle_template_labels(component: Any) -> Iterator[str]:
    """Yield producer labels embedded in Paddle tensor marker templates."""
    if isinstance(component, dict):
        if component.get("kind") == "tensor" and isinstance(component.get("label"), str):
            yield component["label"]
            return
        for value in component.values():
            yield from _paddle_template_labels(value)
    elif isinstance(component, (tuple, list)):
        for item in component:
            yield from _paddle_template_labels(item)


def _extra_node_parent_labels(member: Any) -> tuple[str, ...]:
    """Extract parent labels retained inside backend-native capture metadata."""
    labels: list[str] = []
    op_positions = getattr(member.op, "parent_arg_positions", None)
    if isinstance(op_positions, dict):
        for group_key in ("args", "kwargs"):
            group = op_positions.get(group_key)
            if isinstance(group, dict):
                labels.extend(str(label) for label in group.values() if label is not None)
    target = member.target
    if target is not None:
        target_positions = getattr(target, "parent_arg_positions", None)
        if isinstance(target_positions, (tuple, list)):
            labels.extend(str(label) for _pos, label in target_positions if label is not None)
        for attr in ("arg_leaf_labels", "kwarg_leaf_labels"):
            leaf_labels = getattr(target, attr, None)
            if isinstance(leaf_labels, dict):
                for group in leaf_labels.values():
                    labels.extend(str(lbl) for lbl in group if lbl is not None)
            elif isinstance(leaf_labels, (tuple, list)):
                for group in leaf_labels:
                    labels.extend(str(lbl) for lbl in group if lbl is not None)
        for inp in getattr(target, "inputs", None) or ():
            label = getattr(inp, "producer_label_raw", None) or getattr(
                inp, "source_label_raw", None
            )
            if label is not None:
                labels.append(str(label))
    labels.extend(_paddle_template_labels(member.args_template))
    labels.extend(_paddle_template_labels(member.kwargs_template))
    return tuple(labels)


def _all_node_parents(member: Any) -> tuple[str, ...]:
    """Return every parent label referenced by graph edges, templates, or native captures."""
    return (
        *member.parents,
        *(ref.value_id for ref in iter_replay_value_refs(member.args_template)),
        *(ref.value_id for ref in iter_replay_value_refs(member.kwargs_template)),
        *_extra_node_parent_labels(member),
    )


def segment_retained_ids(
    graph: SplitTraceGraph,
    plan: Any,
    *,
    is_suffix: bool,
) -> frozenset[str]:
    """Return canonical IDs that a prefix or suffix segment must keep live."""
    if not is_suffix:
        return frozenset() if plan is None else frozenset(plan.boundary_node_ids)
    retained = set(graph.output_node_ids)
    for node_id in graph.output_node_ids:
        retained.update(
            graph.node_id_by_alias.get(parent, parent)
            for parent in graph.node_by_id[node_id].parents
        )
    return frozenset(retained)


def release_schedule(
    graph: SplitTraceGraph,
    node_ids: frozenset[str],
    retained_ids: frozenset[str],
) -> dict[str, tuple[str, ...]]:
    """Plan value-reference releases after each executed call, preserving aliases.

    Parameters
    ----------
    graph:
        Normalized graph whose multi-output calls execute once as a group.
    node_ids:
        Nodes executed by this segment.
    retained_ids:
        Boundary or final-output values needed after the segment finishes.

    Returns
    -------
    dict
        First node of each executed call mapped to values whose last use is
        that call. Only Python references are released: views and autograd
        retain their own storage and saved tensors normally.
    """

    steps: list[str] = []
    last_use: dict[str, int] = {}
    executed: set[str] = set()
    for node in graph.nodes:
        skip = node.is_input or (node.is_output and node.target is None)
        if node.canonical_id not in node_ids or skip:
            continue
        source = node.is_buffer or (node.target is None and not node.parents)
        call = None if source else graph.replay_call_by_output_id.get(node.canonical_id)
        call_id = node.canonical_id if call is None else call.call_id
        if call_id in executed:
            continue
        executed.add(call_id)
        index = len(steps)
        steps.append(node.canonical_id)
        members = (
            (node,)
            if call is None
            else tuple(
                graph.node_by_id[node_id] for node_id in call.output_node_ids if node_id in node_ids
            )
        )
        for member in members:
            last_use.setdefault(member.canonical_id, index)
            for parent in _all_node_parents(member):
                last_use[graph.node_id_by_alias.get(parent, parent)] = index

    releases: dict[str, list[str]] = {}
    for value_id, index in last_use.items():
        if value_id not in retained_ids:
            releases.setdefault(steps[index], []).append(value_id)
    return {node_id: tuple(values) for node_id, values in releases.items()}
