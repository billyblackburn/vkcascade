"""Tests for vkbio (Clara Parabricks / cuAlign-style Vulkan GPU Genomics) & vktensors.nn.Conv1d."""

from collections import Counter

import numpy as np

import vkbio
import vknumbers as vnp
import vktensors as vt
import vktensors.nn as nn


def _ref_sw(q: str, t: str, match=2, mismatch=-1, gap=-2) -> int:
    m, n = len(q), len(t)
    H = np.zeros((m + 1, n + 1), dtype=np.int32)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            sub = match if (q[i - 1] == t[j - 1] and q[i - 1] in "ACGT") else mismatch
            H[i, j] = max(0, H[i - 1, j - 1] + sub, H[i - 1, j] + gap, H[i, j - 1] + gap)
    return int(H.max())


def _ref_nw(q: str, t: str, match=2, mismatch=-1, gap=-2) -> int:
    m, n = len(q), len(t)
    H = np.zeros((m + 1, n + 1), dtype=np.int32)
    for i in range(m + 1):
        H[i, 0] = i * gap
    for j in range(n + 1):
        H[0, j] = j * gap
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            sub = match if (q[i - 1] == t[j - 1] and q[i - 1] in "ACGT") else mismatch
            H[i, j] = max(H[i - 1, j - 1] + sub, H[i - 1, j] + gap, H[i, j - 1] + gap)
    return int(H[m, n])


def test_dna_encoding_revcomp_gc_onehot_and_fasta(tmp_path):
    seqs = ["ACGTNACGTT", "GGGGCCCCAA", "ATATATATNN"]
    enc = vkbio.encode_dna(seqs)
    assert enc.shape == (3, 10)
    assert vkbio.decode_dna(enc) == seqs

    rc = vkbio.reverse_complement(enc)
    assert vkbio.decode_dna(rc) == ["AACGTNACGT", "TTGGGGCCCC", "NNATATATAT"]

    gc = vkbio.gc_content(enc).to_numpy()
    assert np.allclose(gc, [4 / 9, 8 / 10, 0.0], atol=1e-5)

    oh = vkbio.one_hot_dna(enc).to_numpy()
    assert oh.shape == (3, 4, 10)
    assert oh[0, 0, 0] == 1.0 and oh[0, 1, 1] == 1.0 and oh[0, 2, 2] == 1.0 and oh[0, 3, 3] == 1.0
    assert oh[0, :, 4].sum() == 0.0  # N -> all zeros

    fpath = tmp_path / "test.fa"
    vkbio.write_fasta(fpath, [("s1", seqs[0]), ("s2", seqs[1])], width=5)
    assert vkbio.read_fasta(fpath) == [("s1", seqs[0]), ("s2", seqs[1])]


def test_gpu_kmer_counts_frequency_matrix_and_jaccard():
    rng = np.random.default_rng(7)
    bases = np.array(list("ACGT"))
    seqs = ["".join(rng.choice(bases, size=80)) for _ in range(32)]
    seqs[0] = seqs[0][:20] + "N" + seqs[0][21:]  # verify N-skipping

    k = 5
    u_codes, counts = vkbio.kmer_counts(seqs, k=k)
    gpu_dict = {vkbio.decode_kmer(int(c), k): int(n) for c, n in zip(u_codes.to_numpy(), counts.to_numpy())}

    ref = Counter()
    for s in seqs:
        for i in range(len(s) - k + 1):
            sub = s[i : i + k]
            if "N" not in sub:
                ref[sub] += 1
    assert gpu_dict == dict(ref)

    # Frequency matrix [B, 4^3 = 64]
    mat = vkbio.kmer_frequency_matrix(seqs, k=3, normalize=True).to_numpy()
    assert mat.shape == (32, 64)
    assert np.allclose(mat.sum(axis=1), 1.0, atol=1e-5)

    # Exact Jaccard
    assert vkbio.kmer_jaccard(seqs[1], seqs[1], k=6) == 1.0
    j_sim = vkbio.kmer_jaccard(seqs[1], seqs[2], k=6)
    assert 0.0 <= j_sim < 0.5


def test_gpu_batched_smith_waterman_and_needleman_wunsch_zero_copy():
    rng = np.random.default_rng(11)
    bases = np.array(list("ACGT"))
    queries = ["".join(rng.choice(bases, size=60)) for _ in range(64)]
    motif = "CAGGTAAGT"
    # Inject motif into first half
    for i in range(32):
        queries[i] = queries[i][:25] + motif + queries[i][34:]

    q_gpu = vkbio.encode_dna(queries)
    m_gpu = vkbio.encode_dna(motif)

    # Warm up shader compilation, then verify 0.00 MB H2D/D2H on GPU alignment
    _ = vkbio.smith_waterman(q_gpu, m_gpu)
    st0 = vnp.memory_info()
    sw_scores = vkbio.smith_waterman(q_gpu, m_gpu)
    nw_scores = vkbio.needleman_wunsch(q_gpu, q_gpu)
    ham_d = vkbio.hamming_distance(q_gpu, q_gpu)
    st1 = vnp.memory_info()
    assert st1["upload_bytes"] - st0["upload_bytes"] == 0
    assert st1["download_bytes"] - st0["download_bytes"] == 0

    sw_np = sw_scores.to_numpy()
    ref_sw = [_ref_sw(q, motif) for q in queries]
    assert np.array_equal(sw_np, ref_sw)
    assert np.all(sw_np[:32] == 18)  # exact 9-bp match * 2 = 18

    assert np.all(nw_scores.to_numpy() == 120)
    assert np.all(ham_d.to_numpy() == 0)

    # Paired NW check
    targets = ["".join(rng.choice(bases, size=40)) for _ in range(16)]
    nw_pair = vkbio.needleman_wunsch(queries[:16], targets).to_numpy()
    assert np.array_equal(nw_pair, [_ref_nw(q, t) for q, t in zip(queries[:16], targets)])

    # Traceback check
    sc, aq, at, sq, st = vkbio.smith_waterman_trace(queries[0], motif)
    assert sc == 18 and aq == motif and at == motif and sq == 25 and st == 0


def test_vktensors_conv1d_autograd_and_dna_pipeline():
    rng = np.random.default_rng(3)
    x_np = rng.standard_normal((4, 4, 24)).astype(np.float32)
    conv = nn.Conv1d(4, 6, kernel_size=5, stride=1, padding=2, seed=42)
    x = vt.Tensor(x_np, requires_grad=True)
    y = conv(x)
    assert y.shape == (4, 6, 24)
    loss = (y * y).sum()
    loss.backward()

    # Numerical finite-difference gradient check on input x and weight
    eps = 1e-3
    gx = x.grad.to_numpy()
    for idx in [(0, 1, 7), (2, 3, 15)]:
        xp, xm = x_np.copy(), x_np.copy()
        xp[idx] += eps
        xm[idx] -= eps
        with vt.no_grad():
            lp = float((conv(vt.Tensor(xp)) ** 2).sum().item())
            lm = float((conv(vt.Tensor(xm)) ** 2).sum().item())
        num = (lp - lm) / (2 * eps)
        assert abs(num - gx[idx]) < 2e-2, (idx, num, gx[idx])

    gw = conv.weight.grad.to_numpy()
    w0 = conv.weight.data.to_numpy().copy()
    for idx in [(0, 2, 1), (3, 0, 4)]:
        wp, wm = w0.copy(), w0.copy()
        wp[idx] += eps
        wm[idx] -= eps
        with vt.no_grad():
            conv.weight.data = vnp.asarray(wp)
            lp = float((conv(vt.Tensor(x_np)) ** 2).sum().item())
            conv.weight.data = vnp.asarray(wm)
            lm = float((conv(vt.Tensor(x_np)) ** 2).sum().item())
        num = (lp - lm) / (2 * eps)
        assert abs(num - gw[idx]) < 2e-2, (idx, num, gw[idx])


def test_load_splice_junctions_dataset():
    seqs, labels, names = vkbio.load_splice_junctions()
    assert len(seqs) >= 3000
    assert len(seqs) == len(labels)
    assert all(len(s) == 60 for s in seqs[:50])
    assert set(labels.tolist()) == {0, 1, 2}
    assert len(names) == 3


def test_extract_kmers_codes_and_canonical_form():
    seq = "ACGTACGT"
    codes = vkbio.extract_kmers([seq], k=3).to_numpy()
    decoded = [vkbio.decode_kmer(int(c), 3) for c in codes]
    assert decoded == ["ACG", "CGT", "GTA", "TAC", "ACG", "CGT"]

    # Canonical k-mers pick the smaller of a k-mer and its reverse complement,
    # so CGT and TAC collapse onto ACG and GTA respectively.
    canonical = vkbio.extract_kmers([seq], k=3, canonical=True).to_numpy()
    assert [vkbio.decode_kmer(int(c), 3) for c in canonical] == \
        ["ACG", "ACG", "GTA", "GTA", "ACG", "ACG"]
