"""JAX split output reconstruction requires complete declared replay evidence."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from dag_helpers import call_ids, close_call_ids

from torchlens._ir.container import DictKey, TupleIndex
from torchlens.split import prepare_graph
from torchlens.split.adapters.jax import JaxGeneratedSuffix, _slice_output_by_path
from torchlens.split.errors import SplitUnsupportedError

pytestmark = [pytest.mark.backend_jax]


@pytest.fixture
def output_runtime() -> Any:
    """Build a small JAX runtime with two unambiguously recorded output leaves."""

    jnp = pytest.importorskip("jax.numpy")

    def model(x: Any) -> Any:
        """Return distinct leaves in an integer-keyed nested container."""

        hidden = jnp.maximum(x, 0)
        result = hidden * 2.0
        return {0: result, 1: [result + 1.0]}

    capture_1_graph = prepare_graph(model, jnp.ones((2, 3)), backend="jax")
    capture_1_dag = capture_1_graph.compute_dag()
    capture_1_partition = capture_1_dag.to_partition(
        close_call_ids(
            capture_1_dag,
            call_ids(capture_1_graph, modules=frozenset({"max"}), ops=frozenset({"max"})),
        )
    )
    return capture_1_graph.materialize(capture_1_graph.analyze(capture_1_partition))


@pytest.mark.parametrize("has_intermediate", [False, True])
def test_jax_missing_output_records_never_guess_last_intermediate(
    output_runtime: Any, has_intermediate: bool
) -> None:
    """Neither an empty nor a nonempty overlay establishes an output contract."""

    runtime = output_runtime
    graph = replace(runtime.trace_graph, output_node_ids=())
    suffix = JaxGeneratedSuffix(
        graph=graph,
        plan=runtime.plan,
        spec=runtime.request,
        node_ids=runtime.plan.suffix_node_ids,
    )
    node = graph.compute_nodes[-1]
    overlay = {node.canonical_id: node.op.out} if has_intermediate else {}
    with pytest.raises(SplitUnsupportedError) as error:
        suffix._reconstruct_output(overlay)
    assert error.value.context.reason == "missing output records"


@pytest.mark.parametrize("retain_parent", [False, True])
def test_jax_missing_computed_output_never_substitutes_parent_or_saved_value(
    output_runtime: Any, retain_parent: bool
) -> None:
    """A final equation's operand and historical activation are not its replay result."""

    runtime = output_runtime
    graph = runtime.trace_graph
    node = graph.node_by_id[graph.output_node_ids[-1]]
    assert node.target is not None and node.op.out is not None and node.parents
    parent = graph.node_by_id[graph.node_id_by_alias[node.parents[0]]]
    overlay = {parent.canonical_id: parent.op.out} if retain_parent else {}
    with pytest.raises(SplitUnsupportedError) as error:
        runtime.segments.suffix._output_leaf(node, overlay)
    assert error.value.context.reason == "missing output replay value"


def test_jax_missing_container_spec_never_guesses_integer_key_container_kind(
    output_runtime: Any,
) -> None:
    """Integer paths alone cannot distinguish a dict from a list or tuple."""

    runtime = output_runtime
    graph = replace(
        runtime.trace_graph,
        nodes=tuple(
            replace(node, output_container_spec=None) for node in runtime.trace_graph.nodes
        ),
    )
    suffix = JaxGeneratedSuffix(
        graph=graph,
        plan=runtime.plan,
        spec=runtime.request,
        node_ids=runtime.plan.suffix_node_ids,
    )
    overlay = {node.canonical_id: node.op.out for node in graph.nodes}
    with pytest.raises(SplitUnsupportedError) as error:
        suffix._reconstruct_output(overlay)
    assert error.value.context.reason == "missing output container specification"


def test_jax_repeated_output_without_occurrence_paths_refuses_typed() -> None:
    """Stripped occurrence paths refuse while returned-slot projection reconstructs aliases."""

    jnp = pytest.importorskip("jax.numpy")

    def model(x: Any) -> Any:
        """Return one array twice at different public container paths."""

        hidden = jnp.maximum(x, 0)
        result = hidden * 2.0
        return {0: result, 1: [result, (result + 1.0,)]}

    graph = prepare_graph(model, jnp.ones((2, 3)), backend="jax")
    dag = graph.compute_dag()
    partition = dag.to_partition(
        close_call_ids(dag, call_ids(graph, modules=frozenset({"max"}), ops=frozenset({"max"})))
    )
    runtime = graph.materialize(graph.analyze(partition))
    assert runtime.batch_validation["status"] == "passed"
    replayed = runtime.replay(jnp.ones((1, 3)))
    assert bool(jnp.allclose(replayed[0], replayed[1][0]))

    stripped = replace(
        runtime.trace_graph,
        nodes=tuple(replace(node, output_container_paths=()) for node in runtime.trace_graph.nodes),
    )
    suffix = JaxGeneratedSuffix(
        graph=stripped,
        plan=runtime.plan,
        spec=runtime.request,
        node_ids=runtime.plan.suffix_node_ids,
    )
    overlay = {node.canonical_id: node.op.out for node in stripped.nodes}
    with pytest.raises(SplitUnsupportedError) as error:
        suffix._reconstruct_output(overlay)
    assert error.value.context.reason == "invalid output container records"


def test_jax_container_path_decodes_neutral_sequence_components() -> None:
    """Neutral sequence indices and integer dictionary keys remain distinct components."""

    leaf = object()
    output = {1: [(leaf,)]}
    path = (DictKey(1), TupleIndex(0), TupleIndex(0))
    assert _slice_output_by_path(output, path) is leaf
