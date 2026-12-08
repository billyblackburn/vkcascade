"""Tests for vkquantum — cuQuantum / cuStateVec-style Vulkan GPU quantum simulator."""

import math

import numpy as np

import vknumbers as vnp
import vkquantum as vkq


def test_single_qubit_gates_and_ry_percentages():
    # X gate flips |0> -> |1> (100%)
    p_x = vkq.QuantumCircuit(1).x(0).probs_dict()
    assert abs(p_x.get("1", 0.0) - 1.0) < 1e-6

    # Hadamard creates exact 50% / 50% superposition, and H*H = I (interference!)
    p_h = vkq.QuantumCircuit(1).h(0).probs_dict()
    assert abs(p_h["0"] - 0.5) < 1e-6 and abs(p_h["1"] - 0.5) < 1e-6
    p_hh = vkq.QuantumCircuit(1).h(0).h(0).probs_dict()
    assert abs(p_hh["0"] - 1.0) < 1e-6

    # RY(theta) dials exact probability P(1) = sin^2(theta / 2)
    for target_pct in (0.0, 0.25, 0.50, 0.75, 1.0):
        theta = 2.0 * math.asin(math.sqrt(target_pct))
        sv = vkq.QuantumCircuit(1).ry(theta, 0).run()
        assert abs(sv.qubit_prob_one(0) - target_pct) < 1e-5


def test_bell_and_16qubit_ghz_zero_host_transfers():
    # 2-qubit Bell state |Phi+> = (|00> + |11>) / sqrt(2)
    qc_bell = vkq.QuantumCircuit(2).h(0).cx(0, 1)
    pd = qc_bell.probs_dict()
    assert set(pd.keys()) == {"00", "11"}
    assert abs(pd["00"] - 0.5) < 1e-6 and abs(pd["11"] - 0.5) < 1e-6
    assert "●" in qc_bell.draw()

    # 16-qubit GHZ state (65,536 amplitudes) -> 0.00 MB H2D / D2H during circuit execution!
    qc_ghz = vkq.QuantumCircuit(16).h(0)
    for q in range(15):
        qc_ghz.cx(q, q + 1)
    _ = qc_ghz.run()  # warm up shader cache

    st0 = vnp.memory_info()
    sv = qc_ghz.run()
    probs = sv.probabilities()
    st1 = vnp.memory_info()
    assert st1["upload_bytes"] - st0["upload_bytes"] == 0
    assert st1["download_bytes"] - st0["download_bytes"] == 0

    p_np = probs.to_numpy()
    assert abs(p_np[0] - 0.5) < 1e-5 and abs(p_np[-1] - 0.5) < 1e-5
    assert abs(float(p_np.sum()) - 1.0) < 1e-4


def test_qft_matches_numpy_fft():
    n = 6
    # Prepare a non-trivial basis state |5> and run GPU QFT
    qc = vkq.QuantumCircuit(n).x(3).x(5).qft()  # binary 000101 = 5
    sv_qft = qc.run().to_complex_numpy()

    x = np.zeros(1 << n, dtype=np.complex64)
    x[5] = 1.0
    # Standard QFT convention uses exp(+2*pi*i * j*k / N) / sqrt(N) == sqrt(N) * ifft(x)
    ref = np.fft.ifft(x) * math.sqrt(1 << n)
    assert np.allclose(sv_qft, ref, atol=1e-4)


def test_grover_search_12_qubits():
    target = 2026
    sv, iters = vkq.grover_search(12, target)
    probs = sv.probabilities().to_numpy()
    assert int(np.argmax(probs)) == target
    assert float(probs[target]) > 0.99
    assert iters == 50


def test_vqe_h2_equilibrium_matches_exact_eigh():
    H = vkq.h2_hamiltonian(0.735)
    exact_e = H.exact_ground_energy()
    assert abs(exact_e - (-1.1373)) < 2e-3

    # Minimal 2-qubit hardware-efficient ansatz: X(0) prepares Hartree-Fock |10>, then RY + CNOT
    def ansatz(theta):
        return (
            vkq.QuantumCircuit(2)
            .x(0)
            .ry(theta[0], 0)
            .ry(theta[1], 1)
            .cx(0, 1)
            .ry(theta[2], 0)
            .ry(theta[3], 1)
        )

    _, vqe_e, hist = vkq.vqe_optimize(ansatz, H, [0.1, -0.1, 0.2, -0.2], steps=55, lr=0.15)
    assert abs(vqe_e - exact_e) < 3e-3, f"VQE {vqe_e:.5f} vs exact {exact_e:.5f}"
    assert hist[-1] < hist[0]


def test_bloch_vector_render_3d_and_widget():
    # |0> -> North Pole (0, 0, +1)
    assert np.allclose(vkq.bloch_vector(vkq.QuantumCircuit(1)), (0.0, 0.0, 1.0), atol=1e-5)
    # X|0> = |1> -> South Pole (0, 0, -1)
    assert np.allclose(vkq.bloch_vector(vkq.QuantumCircuit(1).x(0)), (0.0, 0.0, -1.0), atol=1e-5)
    # H|0> = |+> -> +X Equator (+1, 0, 0)
    assert np.allclose(vkq.bloch_vector(vkq.QuantumCircuit(1).h(0)), (1.0, 0.0, 0.0), atol=1e-5)
    # S*H|0> = |+i> -> +Y Equator (0, +1, 0)
    assert np.allclose(vkq.bloch_vector(vkq.QuantumCircuit(1).h(0).s(0)), (0.0, 1.0, 0.0), atol=1e-5)
    # Entangled Bell state |Phi+> -> center of Bloch sphere (0, 0, 0)
    bell = vkq.QuantumCircuit(2).h(0).cx(0, 1)
    assert np.allclose(vkq.bloch_vector(bell, qubit=0), (0.0, 0.0, 0.0), atol=1e-5)

    # Vulkan 3D render + HDR bloom via vkshader
    img = vkq.render_bloch_3d(vkq.QuantumCircuit(1).ry(math.pi / 3.0, 0), width=160, height=120)
    assert img.rgba.shape == (120, 160, 4)
    assert int(img.rgba[:, :, :3].max()) > 100

    # Interactive HTML5 Canvas widget
    html = vkq.interact_bloch(vkq.QuantumCircuit(1).h(0))._repr_html_()
    assert "<canvas" in html and "Bloch" in html
