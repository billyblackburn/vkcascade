"""vkquantum: Pure-Vulkan GPU Quantum Computing Simulator (cuQuantum / cuStateVec style).

Zero-copy GLSL 450 SPIR-V statevector simulator supporting up to 22+ qubits in VRAM,
fluent :class:`QuantumCircuit` builder, QFT, Grover's Search, and Variational Quantum
Eigensolver (VQE) with exact parameter-shift gradients.
"""

from __future__ import annotations

from . import circuit, state, vqe
from .circuit import QuantumCircuit, grover_search
from .state import StateVector
from .vqe import Hamiltonian, h2_hamiltonian, parameter_shift_grad, vqe_optimize

__all__ = [
    "state",
    "circuit",
    "vqe",
    "StateVector",
    "QuantumCircuit",
    "grover_search",
    "Hamiltonian",
    "h2_hamiltonian",
    "parameter_shift_grad",
    "vqe_optimize",
]
