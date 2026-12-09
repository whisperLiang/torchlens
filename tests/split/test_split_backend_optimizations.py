"""Regression suite covering split backend optimizations and edge contracts."""

from __future__ import annotations

from collections import namedtuple
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from _paddle_subprocess import run_paddle_subprocess
from dag_helpers import call_ids, close_call_ids

from torchlens.split import SplitFeatures, prepare_graph
from torchlens.split._tinygrad_state import tinygrad_lineage_sets

PairOutput = namedtuple("PairOutput", ["primary", "secondary"])


@dataclass
class BoxOutput:
    """Dataclass container output for multi-backend split reconstruction."""

    main: Any
    side: Any


def _assert_containers_close(actual: Any, expected: Any, to_numpy: Any) -> None:
    """Recursively verify exact container structure and numeric equivalence."""
    assert type(actual) is type(expected)
    if isinstance(expected, dict):
        assert list(actual.keys()) == list(expected.keys())
        for key in expected:
            _assert_containers_close(actual[key], expected[key], to_numpy)
        return
    if isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            _assert_containers_close(left, right, to_numpy)
        return
    if hasattr(expected, "main") and hasattr(expected, "side"):
        _assert_containers_close(actual.main, expected.main, to_numpy)
        _assert_containers_close(actual.side, expected.side, to_numpy)
        return
    np.testing.assert_allclose(to_numpy(actual), to_numpy(expected), atol=1e-5, rtol=1e-4)


def _mid_partition(graph: Any) -> Any:
    """Select the prefix up to the midpoint compute call."""
    dag = graph.compute_dag()
    cut_idx = max(1, len(dag.nodes) // 2)
    return dag.to_partition(
        close_call_ids(dag, frozenset(call.call_id for call in dag.nodes[:cut_idx]))
    )


def test_jax_closure_constant_partition_replay_and_minimal_boundary() -> None:
    """JAX suffix-only closure constants stay in suffix without boundary crossing."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    w1 = jnp.arange(24, dtype=jnp.float32).reshape(4, 6) * 0.05
    prefix_bias = jnp.array([0.25, -0.5, 0.75, 0.1, -0.2, 0.3], dtype=jnp.float32)
    w2 = jnp.arange(12, dtype=jnp.float32).reshape(6, 2) * 0.05
    suffix_bias = jnp.array([1.2, -0.8], dtype=jnp.float32)

    def unshared_model(x: Any) -> Any:
        h = jnp.tanh(x @ w1 + prefix_bias)
        return jnp.sin(h @ w2 + suffix_bias) + suffix_bias

    x1 = jnp.ones((1, 4), dtype=jnp.float32) * 0.3
    g1 = prepare_graph(unshared_model, x1, backend="jax")
    d1 = g1.compute_dag()
    p1 = d1.to_partition(close_call_ids(d1, call_ids(g1, ops=frozenset({"tanh"}))))
    rt1 = g1.materialize(g1.analyze(p1))
    for batch in (1, 2, 4):
        xb = jax.random.normal(jax.random.PRNGKey(batch), (batch, 4), dtype=jnp.float32)
        b1 = rt1.run_prefix(xb)
        assert len(b1.tensors) == 1
        np.testing.assert_allclose(
            np.asarray(rt1.run_suffix(b1)), np.asarray(unshared_model(xb)), atol=1e-5, rtol=1e-4
        )

    shared_scale = jnp.array(0.5, dtype=jnp.float32)

    def shared_model(x: Any) -> Any:
        h = jnp.tanh((x * shared_scale) @ w1 + prefix_bias)
        return jnp.sin((h @ w2) * shared_scale + suffix_bias)

    g2 = prepare_graph(shared_model, x1, backend="jax")
    d2 = g2.compute_dag()
    rt2 = g2.materialize(
        g2.analyze(d2.to_partition(close_call_ids(d2, call_ids(g2, ops=frozenset({"tanh"})))))
    )
    b2 = rt2.run_prefix(x1)
    assert len(b2.tensors) <= 2 and all(tuple(v.shape) != (2,) for v in b2.tensors.values())
    np.testing.assert_allclose(
        np.asarray(rt2.run_suffix(b2)), np.asarray(shared_model(x1)), atol=1e-5, rtol=1e-4
    )


def test_mlx_closure_constant_partition_replay_and_minimal_boundary() -> None:
    """MLX suffix-only closure constants stay in suffix without boundary crossing."""
    mx = pytest.importorskip("mlx.core")

    prefix_bias = mx.array([0.25, -0.5, 0.75, 0.1], dtype=mx.float32)
    suffix_bias = mx.array([1.2, -0.8, 0.4, 0.9], dtype=mx.float32)

    def unshared_model(x: Any) -> Any:
        h = mx.tanh(x + prefix_bias)
        return mx.sin(h + suffix_bias) + suffix_bias

    x1 = mx.ones((1, 4), dtype=mx.float32) * 0.3
    g1 = prepare_graph(unshared_model, x1, backend="mlx")
    rt1 = g1.materialize(g1.analyze(_mid_partition(g1)))
    for batch in (1, 2, 4):
        xb = mx.arange(batch * 4, dtype=mx.float32).reshape(batch, 4) * 0.2 - 0.5
        b1 = rt1.run_prefix(xb)
        assert len(b1.tensors) == 1
        actual, expected = rt1.run_suffix(b1), unshared_model(xb)
        mx.eval(actual, expected)
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=1e-5, rtol=1e-4)

    shared_scale = mx.array([1.5, 0.5, 2.0, -1.0], dtype=mx.float32)

    def shared_model(x: Any) -> Any:
        h = mx.tanh(x * shared_scale + prefix_bias)
        return mx.sin(h * shared_scale + suffix_bias)

    g2 = prepare_graph(shared_model, x1, backend="mlx")
    rt2 = g2.materialize(g2.analyze(_mid_partition(g2)))
    actual2 = rt2.run_suffix(rt2.run_prefix(mx.arange(8, dtype=mx.float32).reshape(2, 4) * 0.1))
    expected2 = shared_model(mx.arange(8, dtype=mx.float32).reshape(2, 4) * 0.1)
    mx.eval(actual2, expected2)
    np.testing.assert_allclose(np.asarray(actual2), np.asarray(expected2), atol=1e-5, rtol=1e-4)


def test_jax_container_and_aliased_leaf_outputs() -> None:
    """JAX reconstructs dict, list, namedtuple, registered dataclass, and aliased leaves."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    try:
        jax.tree_util.register_dataclass(BoxOutput, data_fields=["main", "side"], meta_fields=[])
    except ValueError:
        pass

    def model(x: Any) -> Any:
        y = jnp.tanh(x * 1.5 + 0.2) * 0.8
        z = y + 1.0
        return {"a": y, "b": y, "items": [y, z], "pair": PairOutput(y, z), "box": BoxOutput(z, y)}

    x1 = jnp.arange(4, dtype=jnp.float32).reshape(1, 4) * 0.1
    graph = prepare_graph(model, x1, backend="jax")
    rt = graph.materialize(graph.analyze(_mid_partition(graph)))
    for batch in (1, 2):
        xb = jnp.arange(batch * 4, dtype=jnp.float32).reshape(batch, 4) * 0.15
        _assert_containers_close(rt.run_suffix(rt.run_prefix(xb)), model(xb), np.asarray)


def test_tinygrad_container_and_aliased_leaf_outputs() -> None:
    """tinygrad reconstructs dict, list, tuple, namedtuple, and aliased leaves."""
    tg_tensor = pytest.importorskip("tinygrad").Tensor

    def model(x: Any) -> Any:
        y = (x * 1.5 + 0.2).relu() * 0.8
        z = y + 1.0
        return {"a": y, "b": y, "items": [y, z], "pair": PairOutput(y, z), "nested": (z, y)}

    tx1 = tg_tensor(np.arange(4, dtype=np.float32).reshape(1, 4) * 0.1, device="CPU").realize()
    graph = prepare_graph(model, tx1, backend="tinygrad")
    rt = graph.materialize(graph.analyze(_mid_partition(graph)))
    for batch in (1, 2):
        xb = tg_tensor(
            np.arange(batch * 4, dtype=np.float32).reshape(batch, 4) * 0.15, device="CPU"
        ).realize()
        _assert_containers_close(
            rt.run_suffix(rt.run_prefix(xb)), model(xb), lambda t: t.realize().numpy()
        )


def test_jax_backward_prefix_forwards_input_kwargs() -> None:
    """JAX backward_prefix forwards runtime input_kwargs when training."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    def model(x: Any, *, scale: Any) -> Any:
        h = jnp.maximum(x * scale, 0.0)
        return h * 2.0 + 0.5

    x = jnp.array([[-1.0, 2.0], [1.5, -0.5]], dtype=jnp.float32)
    scale = jnp.array([[2.0, 0.5], [1.0, 3.0]], dtype=jnp.float32)
    targets = jnp.ones_like(x)
    graph = prepare_graph(
        model,
        x,
        input_kwargs={"scale": scale},
        backend="jax",
        features=SplitFeatures(training=True),
    )
    rt = graph.materialize(graph.analyze(_mid_partition(graph)))
    boundary = rt.run_training_prefix(x, input_kwargs={"scale": scale})
    loss, grads = rt.train_suffix(boundary, targets)
    prefix_grads = rt.backward_prefix(boundary, grads)
    expected_loss = jnp.mean((model(x, scale=scale) - targets) ** 2)
    expected_x_grad = jax.grad(lambda a: jnp.mean((model(a, scale=scale) - targets) ** 2))(x)
    np.testing.assert_allclose(np.asarray(loss), np.asarray(expected_loss), atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(
        np.asarray(prefix_grads["inputs"][0]), np.asarray(expected_x_grad), atol=1e-5, rtol=1e-4
    )


def test_tinygrad_unrealized_nn_linear_mlp_replay_and_probe() -> None:
    """Unrealized tinygrad.nn.Linear weights pass B=2 probe and replay across batches."""
    tinygrad = pytest.importorskip("tinygrad")
    Tensor, nn = tinygrad.Tensor, tinygrad.nn
    Tensor.manual_seed(17)

    class Mlp:
        def __init__(self) -> None:
            self.l1 = nn.Linear(4, 6)
            self.l2 = nn.Linear(6, 6)
            self.l3 = nn.Linear(6, 6)
            self.l4 = nn.Linear(6, 2)

        def __call__(self, x: Any) -> Any:
            return self.l4(self.l3(self.l2(self.l1(x).relu()).relu()).relu())

    model = Mlp()
    dev = model.l1.weight.device
    sample = Tensor(np.ones((1, 4), dtype=np.float32) * 0.25, device=dev).realize()
    graph = prepare_graph(model, sample, backend="tinygrad")
    assert graph.trace_graph.shape_program is not None
    assert graph.trace_graph.shape_program.batch_probe is not None
    assert graph.trace_graph.shape_program.batch_probe.status == "passed"
    rt = graph.materialize(graph.analyze(_mid_partition(graph)))
    for batch in (1, 2, 4):
        xb = Tensor(
            np.arange(batch * 4, dtype=np.float32).reshape(batch, 4) * 0.1 - 0.5, device=dev
        ).realize()
        np.testing.assert_allclose(
            rt.run_suffix(rt.run_prefix(xb)).numpy(),
            model(xb).realize().numpy(),
            atol=1e-4,
            rtol=1e-4,
        )


def test_tinygrad_residual_diamond_linear_lineage() -> None:
    """24-block residual diamond avoids exponential graph walks and replays accurately."""
    Tensor = pytest.importorskip("tinygrad").Tensor
    scales_a = tuple(Tensor([0.05], device="CPU").realize() for _ in range(24))
    scales_b = tuple(Tensor([0.03], device="CPU").realize() for _ in range(24))

    def model(x: Any) -> Any:
        h = x
        for sa, sb in zip(scales_a, scales_b, strict=True):
            h = (h + h * sa) + (h * sb)
        return h

    sample = Tensor(np.ones((1, 4), dtype=np.float32), device="CPU").realize()
    graph = prepare_graph(model, sample, backend="tinygrad")
    param_ids, const_ids = tinygrad_lineage_sets(graph.trace_graph)
    assert isinstance(param_ids, frozenset) and isinstance(const_ids, frozenset)
    rt = graph.materialize(graph.analyze(_mid_partition(graph)))
    x2 = Tensor(np.full((2, 4), 1.5, dtype=np.float32), device="CPU").realize()
    np.testing.assert_allclose(
        rt.run_suffix(rt.run_prefix(x2)).numpy(), model(x2).realize().numpy(), atol=1e-4, rtol=1e-4
    )


def _assert_release_overlay(
    rt: Any, input_value: Any, run_overlay: Any, *, to_np: Any = np.asarray
) -> None:
    """Verify non-empty liveness releases pop dead intermediates from segment overlays."""
    released = {rid for step in rt.segments.prefix._blueprint.steps for rid in step.release_ids}
    assert released, "Expected non-empty intermediate activation release schedule"
    assert np.isfinite(to_np(rt.run_suffix(rt.run_prefix(input_value)))).all()
    overlay = run_overlay(rt.segments.prefix, input_value)
    for rid in released:
        if rid not in rt.plan.boundary_node_ids:
            assert rid not in overlay


def test_last_use_activation_release_jax_and_mlx() -> None:
    """JAX and MLX segments pop dead intermediate activations from overlay."""
    jnp = pytest.importorskip("jax.numpy")
    mx = pytest.importorskip("mlx.core")

    j_rt = prepare_graph(
        lambda x: jnp.sin(jnp.tanh((x + 1.0) * 2.0) - 0.5) * 3.0, jnp.ones((2, 4)), backend="jax"
    )
    j_rt = j_rt.materialize(j_rt.analyze(_mid_partition(j_rt)))
    _assert_release_overlay(
        j_rt,
        jnp.ones((2, 4)),
        lambda seg, x: seg._execute_steps(
            dict(zip(seg.graph.input_node_ids, [x], strict=True)), None
        ),
    )

    m_rt = prepare_graph(
        lambda x: mx.sin(mx.tanh((x + 1.0) * 2.0) - 0.5) * 3.0, mx.ones((2, 4)), backend="mlx"
    )
    m_rt = m_rt.materialize(m_rt.analyze(_mid_partition(m_rt)))
    _assert_release_overlay(
        m_rt,
        mx.ones((2, 4)),
        lambda seg, x: seg._execute_nodes(dict(zip(seg.graph.input_node_ids, [x], strict=True))),
    )


def test_last_use_activation_release_tf_and_tinygrad() -> None:
    """TensorFlow and tinygrad segments pop dead intermediate activations from overlay."""
    tf = pytest.importorskip("tensorflow")
    tg_tensor = pytest.importorskip("tinygrad").Tensor

    t_rt = prepare_graph(
        lambda x: tf.math.sin(tf.math.tanh((x + 1.0) * 2.0) - 0.5) * 3.0,
        tf.ones((2, 4)),
        backend="tf",
    )
    t_rt = t_rt.materialize(t_rt.analyze(_mid_partition(t_rt)))

    def run_tf_overlay(seg: Any, x: Any) -> dict[str, Any]:
        ov = dict(zip(seg.graph.input_node_ids, [x], strict=True))
        seg._execute_nodes(tf, ov, None)
        return ov

    _assert_release_overlay(t_rt, tf.ones((2, 4)), run_tf_overlay, to_np=lambda t: t.numpy())

    tg_x = tg_tensor.ones(2, 4, device="CPU").realize()
    tg_rt = prepare_graph(
        lambda x: (((x + 1.0) * 2.0).relu() - 0.5).sin() * 3.0, tg_x, backend="tinygrad"
    )
    tg_rt = tg_rt.materialize(tg_rt.analyze(_mid_partition(tg_rt)))
    _assert_release_overlay(
        tg_rt,
        tg_x,
        lambda seg, x: seg._execute_nodes(dict(zip(seg.graph.input_node_ids, [x], strict=True))),
        to_np=lambda t: t.realize().numpy(),
    )


def test_optimized_training_parity_jax_and_mlx() -> None:
    """Optimized JAX and MLX segments preserve exact training gradient parity."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    mx = pytest.importorskip("mlx.core")

    j_fn = lambda x: jnp.tanh(x * 1.5 + 0.2) * 0.7 - 0.1  # noqa: E731
    jx, jy = jnp.array([[0.3, -0.4], [0.8, 0.2]]), jnp.ones((2, 2))
    jg = prepare_graph(j_fn, jx, backend="jax", features=SplitFeatures(training=True))
    jrt = jg.materialize(jg.analyze(_mid_partition(jg)))
    jb = jrt.run_training_prefix(jx)
    jloss, jgrads = jrt.train_suffix(jb, jy)
    jback = jrt.backward_prefix(jb, jgrads)
    jref_loss = jnp.mean((j_fn(jx) - jy) ** 2)
    jref_grad = jax.grad(lambda a: jnp.mean((j_fn(a) - jy) ** 2))(jx)
    np.testing.assert_allclose(np.asarray(jloss), np.asarray(jref_loss), atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(
        np.asarray(jback["inputs"][0]), np.asarray(jref_grad), atol=1e-5, rtol=1e-4
    )

    m_fn = lambda x: mx.tanh(x * 1.5 + 0.2) * 0.7 - 0.1  # noqa: E731
    mx_in, my = mx.array([[0.3, -0.4], [0.8, 0.2]]), mx.ones((2, 2))
    mg = prepare_graph(m_fn, mx_in, backend="mlx", features=SplitFeatures(training=True))
    mrt = mg.materialize(mg.analyze(_mid_partition(mg)))
    mb = mrt.run_training_prefix(mx_in)
    mloss, mgrads = mrt.train_suffix(mb, my)
    mback = mrt.backward_prefix(mb, mgrads)
    mref_loss, mref_grad = mx.value_and_grad(lambda a: mx.mean(mx.square(m_fn(a) - my)))(mx_in)
    mx.eval(mloss, mback["inputs"][0], mref_loss, mref_grad)
    np.testing.assert_allclose(np.asarray(mloss), np.asarray(mref_loss), atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(
        np.asarray(mback["inputs"][0]), np.asarray(mref_grad), atol=1e-5, rtol=1e-4
    )


def test_optimized_training_parity_tf_and_tinygrad() -> None:
    """Optimized TensorFlow and tinygrad segments keep exact training gradient parity."""
    tf = pytest.importorskip("tensorflow")
    tg_tensor = pytest.importorskip("tinygrad").Tensor

    class TfMlp(tf.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = tf.Variable([[1.2, -0.5], [0.4, 0.9]], dtype=tf.float32, name="w1")
            self.w2 = tf.Variable([[0.6, -0.3], [0.8, 1.1]], dtype=tf.float32, name="w2")

        def __call__(self, x: Any) -> Any:
            return tf.matmul(tf.math.tanh(tf.matmul(x, self.w1)), self.w2)

    tf_model = TfMlp()
    tx = tf.constant([[0.3, -0.4], [0.8, 0.2]], dtype=tf.float32)
    ty = tf.ones((2, 2), dtype=tf.float32)
    tg = prepare_graph(tf_model, tx, backend="tf", features=SplitFeatures(training=True))
    trt = tg.materialize(tg.analyze(_mid_partition(tg)))
    tb = trt.run_training_prefix(tx)
    tloss, tgrads = trt.train_suffix(tb, ty)
    tback = trt.backward_prefix(tb, tgrads)
    with tf.GradientTape() as tape:
        tref_loss = tf.reduce_mean(tf.math.squared_difference(tf_model(tx), ty))
    tref_w1_grad = tape.gradient(tref_loss, tf_model.w1)
    np.testing.assert_allclose(tloss.numpy(), tref_loss.numpy(), atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(
        next(iter(tback.values())).numpy(), tref_w1_grad.numpy(), atol=1e-5, rtol=1e-4
    )

    def g_fn(x: Any) -> Any:
        return ((x * 1.5 + 0.2).relu() * 0.7) - 0.1

    gx = tg_tensor(np.array([[0.3, 0.4], [0.8, 0.2]], dtype=np.float32), device="CPU").realize()
    gx.requires_grad = True
    gy = tg_tensor(np.ones((2, 2), dtype=np.float32), device="CPU").realize()
    gg = prepare_graph(g_fn, gx, backend="tinygrad", features=SplitFeatures(training=True))
    grt = gg.materialize(gg.analyze(_mid_partition(gg)))
    gb = grt.run_training_prefix(gx)
    gloss, ggrads = grt.train_suffix(gb, gy)
    grt.backward_prefix(gb, ggrads)
    gx_ref = tg_tensor(gx.numpy(), device="CPU").realize()
    gx_ref.requires_grad = True
    ((g_fn(gx_ref) - gy) ** 2).mean().backward()
    np.testing.assert_allclose(
        gloss.numpy(), ((g_fn(gx) - gy) ** 2).mean().numpy(), atol=1e-5, rtol=1e-4
    )
    np.testing.assert_allclose(gx.grad.numpy(), gx_ref.grad.numpy(), atol=1e-5, rtol=1e-4)


@pytest.mark.heavy
def test_paddle_release_schedule_and_training_parity() -> None:
    """Optimized Paddle blueprint releases intermediates and keeps exact training parity."""
    run_paddle_subprocess(
        """
        import numpy as np
        import paddle
        from dag_helpers import close_call_ids
        from torchlens.split import SplitFeatures, prepare_graph

        paddle.set_device("cpu")

        def model(x):
            h = paddle.nn.functional.relu(x * 1.5 + 0.2)
            return h * 0.7 - 0.1

        x = paddle.to_tensor([[0.3, 0.4], [0.8, 0.2]], dtype="float32", stop_gradient=False)
        y = paddle.ones([2, 2], dtype="float32")
        graph = prepare_graph(model, x, backend="paddle", features=SplitFeatures(training=True))
        dag = graph.compute_dag()
        partition = dag.to_partition(close_call_ids(dag, frozenset(c.call_id for c in dag.nodes[: max(1, len(dag.nodes) // 2)])))
        rt = graph.materialize(graph.analyze(partition))

        released = {rid for step in rt.segments.prefix._blueprint.steps for rid in step.release_ids}
        assert released, "Expected non-empty Paddle release schedule"
        overlay = rt.segments.prefix._execute_nodes_in_context(
            dict(zip(rt.segments.prefix.graph.input_node_ids, [x], strict=True)),
            no_grad=True,
        )
        for rid in released:
            if rid not in rt.plan.boundary_node_ids:
                assert rid not in overlay

        b = rt.run_training_prefix(x)
        loss, b_grads = rt.train_suffix(b, y)
        rt.backward_prefix(b, b_grads)
        x_ref = paddle.to_tensor([[0.3, 0.4], [0.8, 0.2]], dtype="float32", stop_gradient=False)
        ref_loss = paddle.nn.functional.mse_loss(model(x_ref), y)
        ref_loss.backward()
        np.testing.assert_allclose(loss.numpy(), ref_loss.numpy(), atol=1e-5, rtol=1e-4)
        np.testing.assert_allclose(x.grad.numpy(), x_ref.grad.numpy(), atol=1e-5, rtol=1e-4)
        """
    )


def test_torch_fast_guard_certifies_batchnorm_and_deterministic_conv_ops(
    monkeypatch: Any,
) -> None:
    """PyTorch fast guard handles BatchNorm buffers and skips RNG restore on deterministic ops."""
    import torch
    from torch import nn

    import torchlens.split.adapters.torch as torch_adapter
    from torchlens.split import prepare_graph

    class ConvNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(3, 8, 3, padding=1)
            self.bn1 = nn.BatchNorm2d(8)
            self.relu = nn.ReLU(inplace=True)
            self.pool = nn.MaxPool2d(2)
            self.conv2 = nn.Conv2d(8, 8, 3, padding=1)
            self.bn2 = nn.BatchNorm2d(8)
            self.avg = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(8, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.pool(self.relu(self.bn1(self.conv1(x))))
            h = self.relu(self.bn2(self.conv2(h))) + h
            return self.fc(self.avg(h).flatten(1))

    torch.manual_seed(0)
    model = ConvNet().eval()
    x = torch.randn(2, 3, 16, 16)
    graph = prepare_graph(model, x)
    dag = graph.compute_dag()
    cut = frozenset(call.call_id for call in dag.nodes[: len(dag.nodes) // 2])
    rt = graph.materialize(graph.analyze(dag.to_partition(cut)))

    assert rt.segments.prefix._fast_guard_certified is True
    assert rt.segments.suffix._fast_guard_certified is True

    calls: list[Any] = []

    def fail_on_restore(*args: Any, **kwargs: Any) -> Any:
        calls.append(args[0])
        raise AssertionError("deterministic fast-guard should not call RNG restore")

    monkeypatch.setattr(torch_adapter, "execute_with_restored_rng_autocast", fail_on_restore)
    rx = torch.randn(3, 3, 16, 16)
    out = rt.run_suffix(rt.run_prefix(rx))
    torch.testing.assert_close(out, model(rx))
    assert not calls

    stochastic = nn.Sequential(nn.Linear(4, 4), nn.Dropout(p=0.5)).train()
    s_graph = prepare_graph(stochastic, torch.randn(2, 4))
    s_dag = s_graph.compute_dag()
    s_rt = s_graph.materialize(
        s_graph.analyze(s_dag.to_partition(frozenset({s_dag.nodes[0].call_id})))
    )
    assert s_rt.segments.suffix._fast_guard_certified is False


def test_tinygrad_dynamic_shape_src_template_cache_reuses_batch(monkeypatch: Any) -> None:
    """Repeated tinygrad dynamic-batch calls reuse cached rewritten UOp sources."""
    tinygrad = pytest.importorskip("tinygrad")
    nn = tinygrad.nn
    Tensor = tinygrad.Tensor

    from torchlens.split import prepare_graph
    from torchlens.split.adapters.tinygrad import _TinygradGeneratedSegmentBase

    conv = nn.Conv2d(3, 4, 3, padding=1)
    head = nn.Linear(4 * 4 * 4, 3)
    for mod in (conv, head):
        for name in dir(mod):
            val = getattr(mod, name)
            if isinstance(val, Tensor):
                val.to_("CPU").realize()

    def model(x: Any) -> Any:
        h = conv(x).relu().avg_pool2d(kernel_size=(2, 2))
        return head(h.flatten(1))

    x1 = Tensor.ones(1, 3, 8, 8, device="CPU").realize()
    graph = prepare_graph(model, x1, backend="tinygrad")
    dag = graph.compute_dag()
    rt = graph.materialize(
        graph.analyze(
            dag.to_partition(frozenset(c.call_id for c in dag.nodes[: len(dag.nodes) // 2]))
        )
    )

    rewrites: list[str] = []
    orig = _TinygradGeneratedSegmentBase._rewrite_dynamic_uop_src

    def spy_rewrite(self: Any, node: Any, src: list[Any], overlay: dict[str, Any]) -> list[Any]:
        rewrites.append(node.canonical_id)
        return orig(self, node, src, overlay)

    monkeypatch.setattr(_TinygradGeneratedSegmentBase, "_rewrite_dynamic_uop_src", spy_rewrite)
    rx = Tensor.ones(2, 3, 8, 8, device="CPU").realize()
    out1 = rt.run_suffix(rt.run_prefix(rx))
    first_count = len(rewrites)
    assert first_count > 0
    rewrites.clear()
    out2 = rt.run_suffix(rt.run_prefix(rx))
    assert rewrites == []
    expected = model(rx).realize()
    for o in (out1, out2):
        diff = max(
            abs(a - b)
            for row_o, row_e in zip(o.tolist(), expected.tolist(), strict=True)
            for a, b in zip(row_o, row_e, strict=True)
        )
        assert diff < 1e-5


def test_jax_defers_jit_past_first_call_per_shape() -> None:
    """First call per shape stays eager to avoid compiling throwaway probes; second call JITs."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from torchlens.split import prepare_graph

    w1 = jnp.ones((4, 6), dtype=jnp.float32)
    w2 = jnp.ones((6, 2), dtype=jnp.float32)

    def model(x: Any) -> Any:
        return jnp.tanh(jnp.dot(jax.nn.relu(jnp.dot(x, w1)), w2))

    x = jnp.ones((2, 4), dtype=jnp.float32)
    graph = prepare_graph(model, x, backend="jax")
    dag = graph.compute_dag()
    rt = graph.materialize(
        graph.analyze(
            dag.to_partition(frozenset(c.call_id for c in dag.nodes[: len(dag.nodes) // 2]))
        )
    )
    prefix, suffix = rt.segments.prefix, rt.segments.suffix
    assert len(prefix._jit_cache) == 0
    assert len(suffix._jit_cache) == 0

    b1 = rt.run_prefix(x)
    out1 = rt.run_suffix(b1)
    assert len(prefix._jit_cache) == 0
    assert len(suffix._jit_cache) == 0

    b2 = rt.run_prefix(x)
    out2 = rt.run_suffix(b2)
    assert len(prefix._jit_cache) == 1 or len(prefix._blueprint.steps) < 2
    assert len(suffix._jit_cache) == 1 or len(suffix._blueprint.steps) < 2
    expected = model(x)
    np.testing.assert_allclose(np.asarray(out1), np.asarray(expected), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(out2), np.asarray(expected), atol=1e-5, rtol=1e-5)


def test_mlx_scratch_session_initializes_observed_state_arrays() -> None:
    """MLX record scratch sessions must initialize the observed-state cache dict."""

    from types import SimpleNamespace
    from typing import cast

    from torchlens.backends.mlx._record import _scratch_session
    from torchlens.backends.mlx.backend import MLXBackend

    stub_backend = cast(MLXBackend, SimpleNamespace(is_tensor=lambda _: False))
    session = _scratch_session(lambda x: x, None, stub_backend)
    assert session._mlx_observed_state_arrays == {}
