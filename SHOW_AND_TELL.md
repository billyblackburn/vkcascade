# Show and tell: the measurement-driven vkops work

Living tally, started 2026-12-12. Update it by appending an entry with the
measurement and the commit, not by rewriting the old ones. A result that later
turns out to be wrong stays in the record, marked as corrected.

State when this started: `main` at `c16ddfb`, `0.1.0a8` on PyPI.
The wheel `0.1.0a8` contains the advisor work and `buffer_info`, but **not**
the groupby fusion, `var`/`std`, or the advisor warm-up fix. The next release
(a9) carries those.

## How this record works

Append the result when it happens, with the command and the number. Do **not**
regenerate a book notebook for every iteration; let this file carry the
intermediate passes, and update the page only when a result is stable. A
failed attempt is an entry, not an omission.

---

## The short version

| Area | First measurement | Next iteration | Where it stands |
|---|---|---|---|
| Groupby | 15 ops, 6.4 ms, "no cheap win" | 2 ops, 2.8 ms, −57.7% | fused; var/std added; −64.5% on E7 |
| Advisor coverage | 3 ops, 0.365 ms (5%) | 15 ops, ~5.2 ms (72%) | per-op table with wait/unaccounted |
| T4 | 10.8 GB/s cold, 6.2× behind torch | 129.6 GB/s warm | placement device-local; E6 corrected (`befc49b`) |
| Float4 | E6's first suggested fix | 0.91–0.94× on Deck | reverted, recorded |
| Cover | 15 experiments, six parts, E7/E11 mix-up | one-line argument | table generated from E3 |
| Suite | groupby_sum 6.12 ms | 2.72 ms fused | groupby_std added at 3.62 ms |

---

## Earlier work (before this tally)

Pulled from the git history and the book. These are the results that made the
later work possible, including the ones that were measured and abandoned.

### Wins

| Change | Before | After | Evidence |
|---|---|---|---|
| Two-pass `sum` | 30.8 ms (0.5 GB/s, one workgroup) | **0.77 ms** (−97.5%, ~40×) | `fc65faf`, E5 |
| Direct elementwise kernel | ggml: 114 µs fixed + 0.436 ns/elem | direct: 189 µs + 0.295 ns/elem, crossing ~530k; **39 µs batched at 4k**, 81 µs at 262k | `322e5c9`, `24c63fa` |
| Queue elementwise work | wait after every op | batch submits; one wait per batch | `efbf1ab` |
| Buffer pool by default | alloc/free per op | parked buffers reused; allocated/reserved split | `b282fdf`, `b7137a9` |
| 2-D segmented sort | host fallback / per-row dispatch | one workgroup per row, sized to shared memory | `341a27f`, `b9d3007` |
| `histogram2d` edges | last row and column dropped | included | `3a39303` |
| Canvas clipping and strokes | out-of-bounds writes; off-centre strokes | clipped, centred | `e239b21` |
| Line rasterisation | truncation left gaps and could drop the endpoint | rounded samples, endpoint kept | `b33724c` |
| Advisor as a tool | rules of thumb | `advise_call`, `advised`, per-op attribution, history | `d6b2f2e`, `7652d61`, `88a3eba` |
| Book cut to experiments | case studies, 16 chapters | 15 experiments, five parts, zero-copy as an experiment | `56fad18`, `7008993` |

### Failures and limits found early

| What was tried | What happened | What we did | Evidence |
|---|---|---|---|
| Read host memory through the mapping | mapped `memcpy` **0.1 GB/s** vs **7 GB/s** staged; the mapping is write-combined | reverted; kept the staged copy | E4, `docs/chapters/00_transfer_cost.html` |
| First 2-D sort shape | host fallback and per-row dispatch were both measured as wrong for the job | replaced with one-workgroup-per-row segmented sort | `1703e6b`, then `341a27f` |
| Pin GPU clocks for the suite | `--pin-clocks` needs root; this Deck has no `sudo` | flag wired, documented as unusable; bench drift handled with spread/unstable markers | `benchmarks/suite.py` |
| Batch the ggml path | batching only covers direct SPIR-V; ggml stays synchronous at ~114 µs/call | kept direct path for batching; advisor reports the split | code comments, E2 |
| Run Vulkan on Colab | `VK_ERROR_INCOMPATIBLE_DRIVER`: driver present, no ICD JSON | notebook now writes `nvidia_icd.json` when the library exists | `c2228ee` |

---

## Wins

### Library

| Change | Before | After | Evidence |
|---|---|---|---|
| Elementwise kernel accepts slices | `add` on slices 1.07 ms | **0.23 ms** | `f9fa838`, 10k elements |
| Comparisons on the direct path | `not_equal` 1.07 ms | **0.75 ms** | `f9fa838`, before slice fix |
| Groupby: one sort + one reduce | 6.57 ms | **3.67 ms** (1.79×) at 10k | `085e138`, E7 |
| Groupby at scale | 55.5 / 198.7 ms | **14.2 / 41.4 ms** (3.90× / 4.79×) | `085e138`, 1M / 4M |
| Groupby `var`/`std` fused | 7.98 / 59.16 ms | **4.19 / 15.70 ms** (1.90× / 3.77×) | `c16ddfb`, 10k / 1M |
| Groupby accuracy (sum) | 5.19e-4 max error | **3.81e-6** | `085e138`, E7 |
| Groupby accuracy (`std`) | 4.69e-4 max error | **7.63e-6** | `c16ddfb` |
| Suite covers `groupby_std` | not measured | **3.621 ms** | `c16ddfb` |
| `buffer_info()` | *did not exist* | memory type, heap, flags, budget, offset | `37872b8` |
| Buffer map cleanup | maps grew on every free | erased in destroy callback | `37872b8` |

The groupby fusion replaces six steps

```
argsort -> take keys -> boundaries -> take values -> cumsum -> diff
```

with two

```
sort_by_key -> reduce_by_key
```

and the advised table goes from 15 operations to 2. The page's own run:
`7.870 ms -> 2.795 ms (-64.5%)`. An earlier run measured `-57.7%` and
2.41×/4.01×/4.82×; the 10k gain varies with machine state, so the book says
"about 2×", not a single decimal.

### Advisor / tool

| Change | Before | After | Evidence |
|---|---|---|---|
| Package-call coverage | 3 ops / 0.365 ms (5%) | **15 ops / ~5.2 ms (72%)** | `7eb0508`, E7 |
| Idle `record_op` cost | 1.33 µs/op | **0.39 µs/op** | `7eb0508` |
| Verdicts | 2 vague answers | **4 explicit resident/host answers** | `7eb0508`, `96a61d7` |
| Throughput visibility | none | **`gpu GB/s` column + flat-plateau diagnosis** | `7eb0508`, `21ae5dd` |
| Reductions | add/mul only | **`--op sum`** | `96a61d7` |
| Machine-readable output | text only | **`advise_data()` + `--json`** | `9ed6b95` |
| Block comparison | separate `advise_history()` | **inline "vs previous run" delta** | `9ed6b95` |
| Missing time | one ambiguous percentage | **`wait` row + unaccounted line** | `7eb0508` |
| Cold-GPU measurement | 10.8 GB/s published | **two-pass warm-up; 129.6 GB/s** | `3780c54` |

### Book / site

| Change | Result | Commit |
|---|---|---|
| E7 rewritten as diagnosis -> fix | before/after tables and delta in one page | `e9673e9` |
| E6 rewritten as a cold/warm correction | 10.8 GB/s retracted; warm 129.6 GB/s | `befc49b` |
| E6 records the failed float4 attempt | honest negative result | `1991e74` |
| Landing table generated from E3 | impossible to quote a different run | `b27ea16` |
| E3 best-of-three timing | stable numbers; crossover ~500k | `b27ea16` |
| Cover copy cut to one line | 76 -> 42 words, then one argument | `2d16646`, `141f49b` |
| Removed "How this book happened" | Start here moved up the page | `f61a995` |
| Fixed E7/E11 mix-up, six->five parts, wrong table winners | cover matches the book | `b542d4c` |
| Removed unsourced "487 ms" claim | replaced with the measured T4 result | `b542d4c` |
| Colab ICD self-fix | notebook survives a missing driver JSON | `c2228ee` |

---

## Failures, corrections, and things we got wrong

### The T4 was cold, not slow — corrected in E6

The first T4 run measured ~10.8 GB/s flat and the book published "6.2× behind
torch, portable to install but not in performance." A second run, with the GPU
warm, measured **129.6 GB/s at 4M** (388.3 µs) versus 10.8 GB/s cold
(4,655.4 µs). The 4M add is ~105 GB/s in the user's own loop; a pure copy is
120–139 GB/s.

| run | 1M | 4M | torch |
|---|---|---|---|
| cold (first) | 1,228.8 µs / 10.2 GB/s | 4,655.4 µs / 10.8 GB/s | 66.8 GB/s (64M) |
| warm (second) | 154.5 µs / 81.4 GB/s | **388.3 µs / 129.6 GB/s** | **236.8 GB/s** (64M) |

The placement hypothesis was also tested and killed:

```
placement        device-local
host_visible     False
mapped           False
heap             0 (16 GB, 14.4 GB budget)
```

So the "PCIe-shaped ceiling" was a cold-clock/allocator artifact. The advisor
did not warm the GPU; `advise()` now discards a full pass before recording
(`3780c54`). E6 was rewritten with this correction (`befc49b`); the cold and
warm tables, the retraction and the missing 64M comparison are all on the
page. The old "Deck iGPU beats the T4" sentence is gone.

Caveat on the warm comparison: torch's 236.8 GB/s is at **64M**; the warm
vkops 129.6 GB/s is at **4M**. A like-for-like 64M warm vkops number is still
missing, so do not publish a final ratio yet.

### The float4 kernel lost on the Deck

Built, correctness-checked, benchmarked: 0.91–0.94× at 1M–16M (scalar already
66–70 GB/s). Reverted, not shipped. This is a real negative result and E6 now
records it (`1991e74`).

### Measurement drift and stale copies

- The cover showed queued losing by 3–4% at 1M/4M while E3 showed it winning.
  Both were within drift; the cover was a different run. Fixed by best-of-three
  in E3 and generating the cover table from the committed notebook.
- The E3 crossover was corrected from ~300k to ~500k after a stable run; the
  earlier 300k came from a noisy pass.
- `spmv` moves 0.27 ↔ 0.61 ms between sessions with identical input; it is now
  marked unstable in the suite and can no longer fail a run.
- E7 originally said "no cheap win; fusion is a project." That was true inside
  the six-step decomposition; the revised page shows the fused result.

### Bookkeeping errors

- E7/E11 link mix-up; "one buffer stays one buffer" pointed at the wrong page.
- "Six parts … worked examples" described a structure that no longer existed.
- The proof table bolded `gpu queued` at 1M/4M when its own numbers said
  `gpu waiting` was faster.
- "Twenty reference implementations" was off by one; counts are now 21 packages
  / 20 siblings.
- Getting Started said Vulkan 1.1; the loader requires 1.2 (1.3 features
  optional).
- `#architecture` links pointed at a section that no longer exists.
- The unsourced "256 launches cost 487 ms" covered from a deleted notebook.
- E6's C-core claim was 6,300 lines; the C++ core is ~13,000.

### A failing commit reached main

The `sumsq` shader defined its value expression only for sum/mean, so max/min
raised `UnboundLocalError`: 3 cub tests failed. Worse, the commit command piped
pytest through `tail`, whose exit status masked the failure. Fixed in `8a7599b`
and all 381 tests pass. Use `set -o pipefail` (or check pytest's status) before
committing.

### Numerical limits that remain

- `var`/`std` use the one-pass `E[x^2] - E[x]^2` formula. On ordinary data the
  fused path is ~66× more accurate than the old cumsum path; when the mean
  dwarfs the variance both are wrong (fused ~1.97e5 error, legacy ~1.63e7 on a
  1e6-mean test). A two-pass or Welford reduction is the next numerical fix.
- The groupby fast path only covers int32/float32 keys and 1-D float32 values;
  other dtypes fall back.

---

## Open threads

1. **Like-for-like T4 64M warm run** (`advise` twice at 4M/16M/64M, second
   table) and a warm torch 4M/16M/64M comparison. Do not publish a final
   vkops/torch ratio until it exists.
2. **Release a9** with the advisor warm-up, groupby fusion, `var`/`std`, and
   the E6 correction. a8 is on PyPI and verified.
3. **Groupby follow-ups:** skip the sort when keys are already sorted; sort
   once for multi-column frames instead of once per value column; stable
   two-pass variance.
4. **Tool follow-ups:** a number manifest from notebook -> rendered page for
   every printed figure, not just the cover table; a clock-state field in
   `advise_data`.
5. **Housekeeping:** rotate the PyPI token (still outstanding), and the Slang
   PR (#15036) still has no human review.

---

## Reproduce

```bash
# tests
PYTHONPATH=packages pixi run python -m pytest tests -q

# benchmark suite
PYTHONPATH=packages pixi run python benchmarks/suite.py

# groupby before/after (E7)
PYTHONPATH=packages pixi run python scripts/make_e_groupby.py

# advisor, warm or cold
pixi run advise --op sum
```

The book builds with `pixi run docs`; the cover table is synced from
`examples/00_systems/gpu_crossover.ipynb` by `scripts/sync_cover_table.py`.
