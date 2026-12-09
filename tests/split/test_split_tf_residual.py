"""Singleton-batch Keras residuals stay real additions in split replay."""

from __future__ import annotations

from typing import Any

import pytest
from dag_helpers import close_call_ids, smallest_transfer_partitions

from torchlens.split import _tf_capture, prepare_graph
from torchlens.split._tf_capture import batch_stable_keras_add, resolve_keras_tf_numpy_module


@pytest.mark.tf_backend
def test_singleton_spatial_residual_replays_and_restores_keras() -> None:
    """Retain batch-changing residual shape, values, and original Keras callable.

    Parameters
    ----------
    """

    tf = pytest.importorskip("tensorflow")
    keras_numpy = resolve_keras_tf_numpy_module()
    assert keras_numpy is not None

    inputs = tf.keras.Input(shape=(1, 1, 4))
    residual = tf.keras.layers.Add()([inputs, inputs * 2])
    model = tf.keras.Model(inputs, tf.keras.layers.ReLU()(residual))
    original = keras_numpy.add
    with tf.device("/CPU:0"):
        graph = prepare_graph(model, tf.ones((2, 1, 1, 4)), backend="tf")
        for partition in smallest_transfer_partitions(graph):
            runtime = graph.materialize(graph.analyze(partition))
            assert keras_numpy.add is original
            assert runtime.batch_validation["status"] == "passed", runtime.batch_validation
            for batch in (1, 2, 3):
                value = tf.reshape(tf.range(batch * 4, dtype=tf.float32), (batch, 1, 1, 4))
                tf.debugging.assert_equal(runtime.replay(value), model(value))
                assert keras_numpy.add is original


@pytest.mark.tf_backend
def test_keras_add_scope_delegates_other_operands_and_restores_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not replace dtype/broadcast behavior or leak the scoped function.

    Parameters
    ----------
    monkeypatch:
        Restore the delegated Keras function after inspecting its calls.
    """

    tf = pytest.importorskip("tensorflow")
    keras_numpy = resolve_keras_tf_numpy_module()
    assert keras_numpy is not None

    original = keras_numpy.add
    calls: list[tuple[Any, Any]] = []

    def delegate(x1: Any, x2: Any) -> Any:
        """Record operands delegated to the original Keras implementation."""

        calls.append((x1, x2))
        return original(x1, x2)

    monkeypatch.setattr(keras_numpy, "add", delegate)
    with pytest.raises(RuntimeError, match="sentinel"), batch_stable_keras_add():
        tf.debugging.assert_equal(keras_numpy.add(tf.ones((2, 4)), tf.ones((2, 1))), 2.0)
        tf.debugging.assert_equal(keras_numpy.add(tf.ones((1, 4)), 2.0), 3.0)
        assert len(calls) == 2
        raise RuntimeError("sentinel")
    assert keras_numpy.add is delegate


@pytest.mark.tf_backend
def test_keras_subclass_probe_preserves_generated_layer_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reconstructed subclass keeps independent weights and stable capture paths.

    Parameters
    ----------
    monkeypatch:
        Restore the test-only Keras serialization registration.
    """

    tf = pytest.importorskip("tensorflow")

    class ProbeModel(tf.keras.Model):
        """Recreate unnamed layers through Keras' subclass configuration path."""

        def __init__(self, **kwargs: Any) -> None:
            """Let Keras choose globally unique layer names."""

            super().__init__(**kwargs)
            self.hidden = tf.keras.layers.Dense(4, activation="relu")
            self.head = tf.keras.layers.Dense(2)

        def call(self, x: Any) -> Any:
            """Apply two independently named dense layers."""

            return self.head(self.hidden(x))

    monkeypatch.setitem(tf.keras.utils.get_custom_objects(), "ProbeModel", ProbeModel)
    with tf.device("/CPU:0"):
        model = ProbeModel()
        sample = tf.ones((2, 3))
        model(sample)
        names = tuple(layer.name for layer in model.layers)
        weights = tuple(variable.numpy().copy() for variable in model.weights)
        graph = prepare_graph(model, sample, backend="tf")
        dag = graph.compute_dag()
        partition = dag.to_partition(
            close_call_ids(
                dag,
                frozenset(
                    call.call_id for call in dag.nodes[: (len(dag.nodes) - 1) * 50 // 100 + 1]
                ),
            )
        )
        runtime = graph.materialize(graph.analyze(partition))
        assert runtime.batch_validation["status"] == "passed", runtime.batch_validation
        assert tuple(layer.name for layer in model.layers) == names
        for variable, expected in zip(model.weights, weights, strict=True):
            tf.debugging.assert_equal(variable, expected)
        for batch in (1, 2, 3):
            x = tf.reshape(tf.range(batch * 3, dtype=tf.float32), (batch, 3)) / 10
            tf.debugging.assert_near(runtime.replay(x), model(x))


def test_resolve_keras_tf_numpy_module_supports_keras_3_15_and_3_16(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolve both Keras 3.16+ ``ops.numpy`` and Keras 3.15 ``numpy`` module layouts."""

    import sys
    from types import SimpleNamespace

    fake_315 = SimpleNamespace(add=lambda x, y: x + y)
    fake_316 = SimpleNamespace(add=lambda x, y: x + y)

    def fake_import(name: str) -> Any:
        if name in sys.modules:
            return sys.modules[name]
        raise ImportError(name)

    monkeypatch.delitem(sys.modules, "keras.src.backend.tensorflow.ops.numpy", raising=False)
    monkeypatch.setitem(sys.modules, "keras.src.backend.tensorflow.numpy", fake_315)
    monkeypatch.setattr(_tf_capture, "import_module", fake_import)
    assert resolve_keras_tf_numpy_module() is fake_315

    monkeypatch.setitem(sys.modules, "keras.src.backend.tensorflow.ops.numpy", fake_316)
    assert resolve_keras_tf_numpy_module() is fake_316
