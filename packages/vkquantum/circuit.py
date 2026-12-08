"""vkquantum.circuit: Fluent QuantumCircuit builder, QFT, Grover, & ASCII circuit diagrams."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as _np
import vknumbers as vnp
from vknumbers.ndarray import ndarray

from .state import StateVector

__all__ = ["QuantumCircuit", "grover_search"]


class QuantumCircuit:
    """Declarative quantum circuit executed 100% in Vulkan VRAM via :class:`StateVector`.

    Supports method chaining::

        qc = QuantumCircuit(2).h(0).cx(0, 1)
        print(qc.draw())
        print(qc.probs_dict())   # {'00': 0.5, '11': 0.5}
    """

    def __init__(self, n_qubits: int) -> None:
        self.n_qubits = int(n_qubits)
        self.ops: List[Tuple] = []

    def x(self, q: int) -> "QuantumCircuit": self.ops.append(("x", int(q))); return self
    def y(self, q: int) -> "QuantumCircuit": self.ops.append(("y", int(q))); return self
    def z(self, q: int) -> "QuantumCircuit": self.ops.append(("z", int(q))); return self
    def h(self, q: int) -> "QuantumCircuit": self.ops.append(("h", int(q))); return self
    def s(self, q: int) -> "QuantumCircuit": self.ops.append(("s", int(q))); return self
    def sdg(self, q: int) -> "QuantumCircuit": self.ops.append(("sdg", int(q))); return self
    def t(self, q: int) -> "QuantumCircuit": self.ops.append(("t", int(q))); return self
    def rx(self, theta: float, q: int) -> "QuantumCircuit": self.ops.append(("rx", float(theta), int(q))); return self
    def ry(self, theta: float, q: int) -> "QuantumCircuit": self.ops.append(("ry", float(theta), int(q))); return self
    def rz(self, theta: float, q: int) -> "QuantumCircuit": self.ops.append(("rz", float(theta), int(q))); return self
    def p(self, phi: float, q: int) -> "QuantumCircuit": self.ops.append(("p", float(phi), int(q))); return self
    def cx(self, c: int, t: int) -> "QuantumCircuit": self.ops.append(("cx", int(c), int(t))); return self
    cnot = cx
    def cy(self, c: int, t: int) -> "QuantumCircuit": self.ops.append(("cy", int(c), int(t))); return self
    def cz(self, c: int, t: int) -> "QuantumCircuit": self.ops.append(("cz", int(c), int(t))); return self
    def cp(self, phi: float, c: int, t: int) -> "QuantumCircuit": self.ops.append(("cp", float(phi), int(c), int(t))); return self
    def rzz(self, theta: float, a: int, b: int) -> "QuantumCircuit": self.ops.append(("rzz", float(theta), int(a), int(b))); return self
    def swap(self, a: int, b: int) -> "QuantumCircuit": self.ops.append(("swap", int(a), int(b))); return self
    def oracle_phase_flip(self, target_index: int) -> "QuantumCircuit":
        self.ops.append(("oracle", int(target_index)))
        return self
    def grover_diffuser(self) -> "QuantumCircuit":
        self.ops.append(("diffuser",))
        return self

    def qft(self, qubits: Optional[Sequence[int]] = None, do_swaps: bool = True) -> "QuantumCircuit":
        """Append a Quantum Fourier Transform (QFT) over ``qubits`` (defaults to all qubits)."""
        qs = list(range(self.n_qubits)) if qubits is None else [int(q) for q in qubits]
        n = len(qs)
        for i in range(n):
            self.h(qs[i])
            for j in range(i + 1, n):
                angle = math.pi / float(1 << (j - i))
                self.cp(angle, qs[j], qs[i])
        if do_swaps:
            for i in range(n // 2):
                self.swap(qs[i], qs[n - 1 - i])
        return self

    def run(self, initial_state: Optional[StateVector] = None, batched: bool = True, dtype: Any = None) -> StateVector:
        """Execute the circuit on Vulkan GPU and return the resulting :class:`StateVector`."""
        sv = StateVector(self.n_qubits, dtype=dtype) if initial_state is None else initial_state.copy()

        def _exec_ops() -> None:
            for op in self.ops:
                name = op[0]
                if name == "x": sv.x(op[1])
                elif name == "y": sv.y(op[1])
                elif name == "z": sv.z(op[1])
                elif name == "h": sv.h(op[1])
                elif name == "s": sv.s(op[1])
                elif name == "sdg": sv.sdg(op[1])
                elif name == "t": sv.t(op[1])
                elif name == "rx": sv.rx(op[1], op[2])
                elif name == "ry": sv.ry(op[1], op[2])
                elif name == "rz": sv.rz(op[1], op[2])
                elif name == "p": sv.p(op[1], op[2])
                elif name == "cx": sv.cx(op[1], op[2])
                elif name == "cy": sv.cy(op[1], op[2])
                elif name == "cz": sv.cz(op[1], op[2])
                elif name == "cp": sv.cp(op[1], op[2], op[3])
                elif name == "rzz": sv.rzz(op[1], op[2], op[3])
                elif name == "swap": sv.swap(op[1], op[2])
                elif name == "oracle": sv.oracle_phase_flip(op[1])
                elif name == "diffuser": sv.grover_diffuser()

        # Batch all pure-SPIR-V gates into a single Vulkan command buffer submission!
        has_diffuser = any(op[0] == "diffuser" for op in self.ops)
        if batched and not has_diffuser:
            with vnp.batch():
                _exec_ops()
        else:
            _exec_ops()
        return sv

    def probabilities(self) -> ndarray:
        return self.run().probabilities()

    def probs_dict(self, min_prob: float = 1e-4) -> Dict[str, float]:
        return self.run().probs_dict(min_prob=min_prob)

    def sample(self, shots: int = 1024, seed: Optional[int] = None) -> Dict[str, int]:
        return self.run().sample(shots=shots, seed=seed)

    def draw(self) -> str:
        """Render a clean ASCII quantum circuit diagram."""
        wires = [f"q{q}: |0>─" for q in range(self.n_qubits)]
        for op in self.ops:
            name = op[0]
            col = ["─"] * self.n_qubits
            w = 5
            if name in ("x", "y", "z", "h", "s", "t"):
                lbl = f"[{name.upper()}]"
                w = len(lbl) + 2
                col[op[1]] = f"─{lbl}─"
            elif name == "sdg":
                lbl = "[S†]"
                w = len(lbl) + 2
                col[op[1]] = f"─{lbl}─"
            elif name in ("rx", "ry", "rz", "p"):
                lbl = f"[{name.upper()}({op[1]:.2f})]"
                w = len(lbl) + 2
                col[op[2]] = f"─{lbl}─"
            elif name in ("cx", "cy", "cz"):
                c, t = op[1], op[2]
                t_lbl = "[⊕]" if name == "cx" else f"[{name[1].upper()}]"
                w = len(t_lbl) + 2
                col[c] = "─" * (w // 2) + "●" + "─" * (w - w // 2 - 1)
                col[t] = f"─{t_lbl}─"
                lo, hi = min(c, t), max(c, t)
                for mid in range(lo + 1, hi):
                    col[mid] = "─" * (w // 2) + "│" + "─" * (w - w // 2 - 1)
            elif name == "cp":
                c, t = op[2], op[3]
                lbl = f"[P({op[1]:.2f})]"
                w = len(lbl) + 2
                col[c] = "─" * (w // 2) + "●" + "─" * (w - w // 2 - 1)
                col[t] = f"─{lbl}─"
                lo, hi = min(c, t), max(c, t)
                for mid in range(lo + 1, hi):
                    col[mid] = "─" * (w // 2) + "│" + "─" * (w - w // 2 - 1)
            elif name in ("swap", "rzz"):
                a, b = (op[1], op[2]) if name == "swap" else (op[2], op[3])
                sym = "×" if name == "swap" else "ZZ"
                w = len(sym) + 4
                col[a] = f"─[{sym}]─"
                col[b] = f"─[{sym}]─"
                for mid in range(min(a, b) + 1, max(a, b)):
                    col[mid] = "─" * (w // 2) + "│" + "─" * (w - w // 2 - 1)
            elif name in ("oracle", "diffuser"):
                lbl = "[Oracle]" if name == "oracle" else "[Diff]"
                w = len(lbl) + 2
                for q in range(self.n_qubits):
                    col[q] = f"─{lbl}─"
            for q in range(self.n_qubits):
                wires[q] += col[q] if len(col[q]) == w else ("─" * w)
        return "\n".join(wires)


def grover_search(
    n_qubits: int,
    target: int,
    iterations: Optional[int] = None,
    dtype: Any = _np.float32,
) -> Tuple[StateVector, int]:
    """Run Grover's Quantum Search on Vulkan GPU for a marked item ``target`` in ``2**n_qubits`` items.

    Returns ``(final_statevector, num_iterations)``.
    """
    N = 1 << int(n_qubits)
    if not 0 <= int(target) < N:
        raise ValueError(f"target {target} out of range for {n_qubits} qubits (0..{N - 1})")
    iters = int(round((math.pi / 4.0) * math.sqrt(N))) if iterations is None else int(iterations)
    sv = StateVector(n_qubits, dtype=dtype)
    with vnp.batch():
        for q in range(n_qubits):
            sv.h(q)
    for _ in range(iters):
        sv.oracle_phase_flip(target)
        sv.grover_diffuser()
    return sv, iters
