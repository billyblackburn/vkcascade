# vkmachine — a bytecode machine in VRAM

A small SPMD (single-program, multiple-data) machine for teaching what it takes
to keep *state* on the GPU. Every lane owns eight `f32` registers, a program
counter, a halt flag and a slice of global memory — all of it in device
buffers. One dispatch advances every lane by `steps` instructions.

This is deliberately not Python. The instruction set is straight-line, typed
and branch-free; `JMP` across lanes is the divergence lesson for a later
chapter.

## Instruction set

Five `int32` words per instruction: `op, a, b, c, d`.

| Op | Mnemonic | Semantics |
|---|---|---|
| 0 | `HALT` | stop this lane |
| 1 | `LDI` | `r[a] = imm[d]` |
| 2 | `ADD` | `r[a] = r[b] + r[c]` |
| 3 | `SUB` | `r[a] = r[b] - r[c]` |
| 4 | `MUL` | `r[a] = r[b] * r[c]` |
| 5 | `FMA` | `r[a] = r[b] * r[c] + r[d]` |
| 6 | `LD` | `r[a] = mem[lane][d]` |
| 7 | `ST` | `mem[lane][a] = r[b]` |

## Run it

```bash
cd <repo>
PYTHONPATH=packages:labs/vkmachine pixi run python labs/vkmachine/test_vkmachine.py
PYTHONPATH=packages:labs/vkmachine pixi run python labs/vkmachine/demo.py
```

`test_vkmachine.py` checks every opcode against a NumPy interpreter at 1, 63,
64, 1,000 and 1,048,576 lanes, and at 1, 7 and 64 steps per dispatch.

Measured on the Steam Deck (Vangogh APU):

| | |
|---|---|
| program | 13 instructions |
| lanes | 1,048,576 |
| upload | 14.3 ms |
| execute | 9.1 ms (one dispatch, 32 steps/lane) |
| max abs error | 0 |
| throughput | 115 M lanes/s |

## Why it exists

- The host never holds the program state: `pc`, registers, memory and halt flags
  are buffers, and a run is just a dispatch loop.
- It makes the launch floor visible: at `steps=1`, the same 13-instruction
  program costs 13 dispatches, which is slower than one dispatch doing 32 steps
  per lane.
- It is the honest version of "a language that runs on the GPU": a tiny typed
  vector ISA, not CPython.

## Limits

- No branches, no loops, no calls, no dynamic allocation.
- No cross-lane operations yet (no reductions or shuffles) — those belong with
  the branch/divergence work.
- One program for all lanes (SPMD), so every lane executes the same stream.
