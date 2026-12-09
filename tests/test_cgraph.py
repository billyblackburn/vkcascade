"""Tests for vnp.Graph (multi-op persistent ggml_cgraph) and vktensors.compile(model)."""

import numpy as np
import vknumbers as vnp
import vktensors as vt


def test_vnp_graph_multi_op_and_rebind_replay():
    rng = np.random.default_rng(7)
    x1 = vnp.array(rng.normal(size=(32, 64)).astype(np.float32))
    x2 = vnp.array(rng.normal(size=(32, 64)).astype(np.float32))
    w1 = vnp.array(rng.normal(scale=0.1, size=(128, 64)).astype(np.float32))
    b1 = vnp.array(rng.normal(scale=0.1, size=(128,)).astype(np.float32))
    w2 = vnp.array(rng.normal(scale=0.1, size=(16, 128)).astype(np.float32))
    b2 = vnp.array(rng.normal(scale=0.1, size=(16,)).astype(np.float32))

    # Build a single persistent ggml_cgraph for a 2-layer MLP + GELU + Softmax
    g = vnp.Graph()
    gx = g.input(x1)
    h = (gx @ g.input(w1.T) + g.input(b1)).gelu()
    logits = h @ g.input(w2.T) + g.input(b2)
    probs = logits.softmax()
    (out_arr,) = g.compile(probs)
    assert g.num_nodes >= 6

    g.run()
    # Compare against eager reference
    h_ref = vnp.gelu(x1 @ w1.T + b1)
    l_ref = h_ref @ w2.T + b2
    l_np = l_ref.to_numpy()
    p_ref = np.exp(l_np - l_np.max(axis=1, keepdims=True))
    p_ref = p_ref / p_ref.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(out_arr.to_numpy(), p_ref, rtol=1e-4, atol=1e-4)

    # Replay with O(1) input rebinding on x2 (zero graph rebuild!)
    g.rebind(gx, x2)
    g.run()
    h_ref2 = vnp.gelu(x2 @ w1.T + b1)
    l_np2 = (h_ref2 @ w2.T + b2).to_numpy()
    p_ref2 = np.exp(l_np2 - l_np2.max(axis=1, keepdims=True))
    p_ref2 = p_ref2 / p_ref2.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(out_arr.to_numpy(), p_ref2, rtol=1e-4, atol=1e-4)


def test_vktensors_compile_sequential_inference_and_training():
    rng = np.random.default_rng(13)
    model = vt.nn.Sequential(
        vt.nn.Linear(64, 128),
        vt.nn.LayerNorm(128),
        vt.nn.GELU(),
        vt.nn.Linear(128, 64),
        vt.nn.ReLU(),
        vt.nn.Linear(64, 10),
    )
    compiled = vt.compile(model)

    X1 = vt.Tensor(rng.normal(size=(32, 64)).astype(np.float32))
    X2 = vt.Tensor(rng.normal(size=(32, 64)).astype(np.float32))

    with vt.no_grad():
        y_eager1 = model(X1).to_numpy()
        y_comp1 = compiled(X1).to_numpy()
        np.testing.assert_allclose(y_comp1, y_eager1, rtol=1e-4, atol=1e-4)

        # Replay on new batch X2
        y_eager2 = model(X2).to_numpy()
        y_comp2 = compiled(X2).to_numpy()
        np.testing.assert_allclose(y_comp2, y_eager2, rtol=1e-4, atol=1e-4)

    # Ensure training mode (autograd) still works transparently
    opt = vt.optim.AdamW(model.parameters(), lr=1e-3)
    y_tgt = vnp.array(rng.integers(0, 10, size=32, dtype=np.int32), dtype=np.int32)
    opt.zero_grad()
    loss = vt.F.cross_entropy(compiled(X1), y_tgt)
    loss.backward()
    opt.step()
    assert float(loss.item()) > 0.0
