"""vkquantum: Pure-Vulkan GPU Quantum Computing Simulator (cuQuantum / cuStateVec style).

Zero-copy GLSL 450 SPIR-V statevector simulator supporting up to 22+ qubits in VRAM,
fluent :class:`QuantumCircuit` builder, 3D Bloch sphere renderer & interactive widget,
QFT, Grover's Search, and Variational Quantum Eigensolver (VQE).
"""

from __future__ import annotations

from . import bloch, circuit, state, vqe
from .bloch import BlochWidget, bloch_vector, interact_bloch, render_bloch_3d
from .circuit import QuantumCircuit, grover_search
from .state import StateVector, fp64_supported
from .vqe import Hamiltonian, h2_hamiltonian, parameter_shift_grad, vqe_optimize

__all__ = [
    "state",
    "circuit",
    "vqe",
    "bloch",
    "StateVector",
    "fp64_supported",
    "QuantumCircuit",
    "grover_search",
    "Hamiltonian",
    "h2_hamiltonian",
    "parameter_shift_grad",
    "vqe_optimize",
    "BlochWidget",
    "bloch_vector",
    "render_bloch_3d",
    "interact_bloch",
]

from vkops import __version__  # noqa: F401  (the distribution owns the version)
