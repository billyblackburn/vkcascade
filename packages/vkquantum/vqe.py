"""vkquantum.vqe: Variational Quantum Eigensolver (VQE), Molecular Hamiltonians & Parameter-Shift Gradients."""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as _np

import vknumbers as vnp

from .circuit import QuantumCircuit
from .state import StateVector

__all__ = [
    "Hamiltonian",
    "h2_hamiltonian",
    "parameter_shift_grad",
    "vqe_optimize",
]

# Tabulated 2-qubit Bravyi-Kitaev H2 molecular Hamiltonian coefficients (STO-3G, Hartree, incl. nuclear repulsion)
# Exact ground-state energy at equilibrium R = 0.735 Å is -1.1373 Ha; rises smoothly as bond stretches to 2.50 Å.
# H(R) = g0*II + g1*ZI + g2*IZ + g3*ZZ + g4*XX + g5*YY
_H2_TABLE: List[Tuple[float, float, float, float, float, float, float]] = [
    # (R_angstrom, g0,      g1,       g2,       g3,      g4,      g5)
    (0.30,  0.9450,  0.8086,  -0.8086, -0.0112,  0.1699,  0.1699),
    (0.50,  0.1145,  0.5831,  -0.5831, -0.0112,  0.1743,  0.1743),
    (0.735, -0.2743, 0.3979,  -0.3979, -0.0112,  0.1809,  0.1809),
    (1.00,  -0.4648, 0.2464,  -0.2464, -0.0112,  0.1912,  0.1912),
    (1.30,  -0.5310, 0.1417,  -0.1417, -0.0112,  0.2054,  0.2054),
    (1.60,  -0.5175, 0.0815,  -0.0815, -0.0112,  0.2218,  0.2218),
    (2.00,  -0.4710, 0.0398,  -0.0398, -0.0112,  0.2435,  0.2435),
    (2.50,  -0.4220, 0.0171,  -0.0171, -0.0112,  0.2640,  0.2640),
]

_PAULI_MATS = {
    "I": _np.array([[1, 0], [0, 1]], dtype=_np.complex64),
    "X": _np.array([[0, 1], [1, 0]], dtype=_np.complex64),
    "Y": _np.array([[0, -1j], [1j, 0]], dtype=_np.complex64),
    "Z": _np.array([[1, 0], [0, -1]], dtype=_np.complex64),
}


class Hamiltonian:
    """Weighted sum of Pauli strings ``H = sum_k coeff_k * P_k`` evaluated on Vulkan GPU."""

    def __init__(self, terms: Sequence[Tuple[float, str]]) -> None:
        if not terms:
            raise ValueError("Hamiltonian requires at least one (coeff, pauli_str) term")
        self.terms: List[Tuple[float, str]] = [(float(c), str(p)) for c, p in terms]
        self.n_qubits = len(self.terms[0][1])

    def expectation(self, sv: StateVector) -> float:
        """Exact energy expectation ``<psi| H |psi>`` computed on Vulkan GPU."""
        return float(sum(c * sv.expectation_pauli(p) for c, p in self.terms))

    def to_matrix(self) -> vnp.ndarray:
        """Build the exact real-symmetric ``(2**n, 2**n)`` matrix in VRAM (for small ``n <= 8``)."""
        dim = 1 << self.n_qubits
        H = _np.zeros((dim, dim), dtype=_np.complex64)
        for coeff, pstr in self.terms:
            m = _PAULI_MATS[pstr[0]]
            for ch in pstr[1:]:
                m = _np.kron(m, _PAULI_MATS[ch])
            H += coeff * m
        return vnp.asarray(H.real.astype(_np.float32))

    def exact_ground_energy(self) -> float:
        """Exact ground-state energy via ``vknumbers.linalg.eigh`` (GPU Jacobi eigensolver)."""
        eigvals, _ = vnp.linalg.eigh(self.to_matrix())
        return float(vnp.min(eigvals).item())


def h2_hamiltonian(bond_length: float = 0.735) -> Hamiltonian:
    """Return the 2-qubit Bravyi-Kitaev ``H2`` molecular Hamiltonian at ``bond_length`` (Å).

    Linearly interpolates standard STO-3G quantum-chemistry coefficients between
    ``0.30 Å`` and ``2.50 Å`` (equilibrium bond length ``0.735 Å`` -> ``-1.1373 Ha``).
    """
    rs = [row[0] for row in _H2_TABLE]
    r = max(rs[0], min(rs[-1], float(bond_length)))
    idx = 0
    for i in range(len(rs) - 1):
        if rs[i] <= r <= rs[i + 1]:
            idx = i
            break
    r0, *c0 = _H2_TABLE[idx]
    r1, *c1 = _H2_TABLE[idx + 1]
    t = 0.0 if r1 == r0 else (r - r0) / (r1 - r0)
    g0, g1, g2, g3, g4, g5 = [a + t * (b - a) for a, b in zip(c0, c1)]
    return Hamiltonian([
        (g0, "II"),
        (g1, "ZI"),
        (g2, "IZ"),
        (g3, "ZZ"),
        (g4, "XX"),
        (g5, "YY"),
    ])


def parameter_shift_grad(
    ansatz_fn: Callable[[Sequence[float]], QuantumCircuit],
    hamiltonian: Hamiltonian,
    params: Sequence[float],
) -> List[float]:
    """Exact hardware-compatible parameter-shift gradient ``dE/dtheta_k = 0.5*(E(+pi/2) - E(-pi/2))``."""
    p = list(float(x) for x in params)
    shift = math.pi / 2.0
    grads: List[float] = []
    for i in range(len(p)):
        p_plus = list(p); p_plus[i] += shift
        p_minus = list(p); p_minus[i] -= shift
        e_plus = hamiltonian.expectation(ansatz_fn(p_plus).run())
        e_minus = hamiltonian.expectation(ansatz_fn(p_minus).run())
        grads.append(0.5 * (e_plus - e_minus))
    return grads


def vqe_optimize(
    ansatz_fn: Callable[[Sequence[float]], QuantumCircuit],
    hamiltonian: Hamiltonian,
    init_params: Sequence[float],
    *,
    steps: int = 60,
    lr: float = 0.15,
) -> Tuple[List[float], float, List[float]]:
    """Minimize ``<psi(theta)| H |psi(theta)>`` using exact parameter-shift gradients + Adam.

    Returns ``(best_params, best_energy, energy_history)``.
    """
    params = [float(x) for x in init_params]
    m = [0.0] * len(params)
    v = [0.0] * len(params)
    b1, b2, eps = 0.9, 0.999, 1e-8
    history: List[float] = []
    best_e = float("inf")
    best_p = list(params)

    for step in range(1, int(steps) + 1):
        e = hamiltonian.expectation(ansatz_fn(params).run())
        history.append(e)
        if e < best_e:
            best_e = e
            best_p = list(params)
        grads = parameter_shift_grad(ansatz_fn, hamiltonian, params)
        for i, g in enumerate(grads):
            m[i] = b1 * m[i] + (1.0 - b1) * g
            v[i] = b2 * v[i] + (1.0 - b2) * g * g
            mh = m[i] / (1.0 - b1 ** step)
            vh = v[i] / (1.0 - b2 ** step)
            params[i] -= lr * mh / (math.sqrt(vh) + eps)

    final_e = hamiltonian.expectation(ansatz_fn(params).run())
    if final_e < best_e:
        best_e = final_e
        best_p = list(params)
    return best_p, best_e, history
