import math
import numpy as np
import vknumbers as vnp
import vkmath as vsp


def test_special_stats_and_spatial_distance():
    # special: expit, erf, ndtr, softmax, logsumexp
    x = np.array([-2.0, 0.0, 2.0], dtype=np.float32)
    np.testing.assert_allclose(vsp.special.expit(x).to_numpy(), 1.0 / (1.0 + np.exp(-x)), atol=1e-5)
    np.testing.assert_allclose(
        vsp.special.erf(x).to_numpy(),
        [math.erf(v) for v in x],
        atol=1e-5,
    )
    np.testing.assert_allclose(vsp.special.ndtr([0.0]).to_numpy(), [0.5], atol=1e-5)
    sm = vsp.special.softmax([[1.0, 2.0, 3.0]]).to_numpy()
    assert abs(float(sm.sum()) - 1.0) < 1e-5

    # stats: norm, zscore, pearsonr, corrcoef
    np.testing.assert_allclose(vsp.stats.norm.cdf([0.0]).to_numpy(), [0.5], atol=1e-5)
    r, p = vsp.stats.pearsonr([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0])
    assert abs(r - 1.0) < 1e-5 and p < 1e-3
    C = vsp.stats.corrcoef(np.array([[1, 2], [2, 4], [3, 6], [4, 8]], dtype=np.float32)).to_numpy()
    np.testing.assert_allclose(C, np.ones((2, 2)), atol=1e-4)

    # spatial.distance: cdist, pdist, squareform
    A = np.array([[0.0, 0.0], [3.0, 4.0]], dtype=np.float32)
    B = np.array([[3.0, 0.0], [0.0, 4.0]], dtype=np.float32)
    D = vsp.spatial.distance.cdist(A, B, metric="euclidean").to_numpy()
    np.testing.assert_allclose(D, [[3.0, 4.0], [4.0, 3.0]], atol=1e-4)
    pd = vsp.spatial.distance.pdist(A)
    np.testing.assert_allclose(pd.to_numpy(), [5.0], atol=1e-4)
    sq = vsp.spatial.distance.squareform(pd).to_numpy()
    np.testing.assert_allclose(sq, [[0.0, 5.0], [5.0, 0.0]], atol=1e-4)


def test_ndimage_signal_and_optimize():
    # ndimage: gaussian_filter & sobel
    img = np.zeros((32, 32), dtype=np.float32)
    img[10:22, 10:22] = 1.0
    blur = vsp.ndimage.gaussian_filter(img, sigma=1.5).to_numpy()
    assert blur.shape == (32, 32) and 0.4 < blur[16, 16] <= 1.01
    edges = vsp.ndimage.sobel(img).to_numpy()
    assert edges[10, 16] > 1.0 and edges[16, 16] < 1e-4

    # signal: 1D convolve & spectrogram
    sig = np.sin(2.0 * np.pi * 50.0 * np.linspace(0, 1, 2048, dtype=np.float32))
    conv = vsp.signal.convolve(sig, [0.25, 0.5, 0.25], mode="same")
    assert conv.size == 2048
    freqs, times, Sxx = vsp.signal.spectrogram(sig, fs=2048.0, nperseg=256, noverlap=128)
    peak_f = float(freqs.to_numpy()[int(np.argmax(Sxx.to_numpy().mean(axis=1)))])
    assert abs(peak_f - 50.0) < 10.0

    # optimize: curve_fit on GPU (y = a * exp(-b * x) + c)
    xg = vnp.linspace(0.0, 4.0, 200, dtype=np.float32)
    yg = 2.5 * vnp.exp(-1.3 * xg) + 0.5
    popt, _ = vsp.optimize.curve_fit(lambda x, a, b, c: a * vnp.exp(-b * x) + c, xg, yg, p0=[1.0, 0.5, 0.0])
    np.testing.assert_allclose(popt, [2.5, 1.3, 0.5], atol=1e-2)


def test_sparse_spmv_and_cg_against_dense():
    dense = np.array([[4.0, 1.0, 0.0],
                      [1.0, 3.0, 1.0],
                      [0.0, 1.0, 2.0]], dtype=np.float32)
    A = vsp.sparse.csr_matrix(dense)
    x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    np.testing.assert_allclose(vsp.sparse.spmv(A, vnp.array(x)).to_numpy(),
                               dense @ x, rtol=1e-5)

    b = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    sol, info = vsp.sparse.linalg.cg(A, vnp.array(b), rtol=1e-6)
    np.testing.assert_allclose(sol.to_numpy(), np.linalg.solve(dense, b), atol=1e-4)
    assert info == 0  # scipy convention: 0 means converged

    # Frobenius norm is the default.
    assert abs(vsp.sparse.linalg.norm(A) - float(np.linalg.norm(dense))) < 1e-4


def test_stats_moments_match_the_definitions():
    a = np.array([1.0, 2.0, 3.0, 10.0], dtype=np.float32)
    d = a - a.mean()
    m2 = np.mean(d ** 2)
    expected_skew = np.mean(d ** 3) / m2 ** 1.5
    expected_kurt = np.mean(d ** 4) / m2 ** 2 - 3.0

    assert abs(float(vsp.stats.skew(vnp.array(a))) - expected_skew) < 1e-4
    assert abs(float(vsp.stats.kurtosis(vnp.array(a))) - expected_kurt) < 1e-4

    z = vsp.stats.zscore(vnp.array(a)).to_numpy()
    np.testing.assert_allclose(z, (a - a.mean()) / a.std(ddof=0), atol=1e-4)
    assert abs(float(z.mean())) < 1e-5


def test_special_logit_erfc_logsumexp():
    p = np.array([0.25, 0.5, 0.75], dtype=np.float32)
    np.testing.assert_allclose(vsp.special.logit(p).to_numpy(),
                               np.log(p / (1 - p)), atol=1e-5)
    x = np.array([0.0, 1.0, 2.0], dtype=np.float32)
    np.testing.assert_allclose(vsp.special.erfc(x).to_numpy(),
                               [math.erfc(float(v)) for v in x], atol=1e-6)
    # Stability: the naive form overflows here.
    big = np.array([1000.0, 1001.0], dtype=np.float32)
    assert abs(float(vsp.special.logsumexp(big)) - 1001.3132616) < 1e-2


def test_ndimage_uniform_filter_and_laplace():
    const = np.ones((8, 8), dtype=np.float32)
    np.testing.assert_allclose(vsp.ndimage.uniform_filter(const, size=3).to_numpy(),
                               const, atol=1e-6)

    delta = np.zeros((9, 9), dtype=np.float32)
    delta[4, 4] = 1.0
    lap = vsp.ndimage.laplace(delta).to_numpy()
    assert abs(float(lap[4, 4]) + 4.0) < 1e-5   # centre sees four neighbours
    assert abs(float(lap.sum())) < 1e-5         # a Laplacian conserves nothing
    assert abs(float(lap[4, 5]) - 1.0) < 1e-5


def test_signal_correlate_matches_numpy():
    a = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    v = np.array([0.5, 1.0], dtype=np.float32)
    for mode in ("full", "valid"):
        np.testing.assert_allclose(vsp.signal.correlate(a, v, mode=mode).to_numpy(),
                                   np.correlate(a, v, mode=mode), atol=1e-5)
    # Odd kernels have an unambiguous centre, so 'same' agrees too.
    k = np.array([1.0, 2.0, 1.0], dtype=np.float32)
    np.testing.assert_allclose(vsp.signal.correlate(a, k, mode="same").to_numpy(),
                               np.correlate(a, k, mode="same"), atol=1e-5)


def test_minimize_finds_a_quadratic_minimum():
    result = vsp.optimize.minimize(lambda x: float(((x - 3.0) ** 2).sum()),
                                   vnp.array(np.array([0.0], dtype=np.float32)))
    np.testing.assert_allclose(result.x, [3.0], atol=1e-2)
    assert float(result.fun) < 1e-6
