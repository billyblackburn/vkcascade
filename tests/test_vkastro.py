import numpy as np
import pytest
import vkastro as vka


def test_skycoord_icrs_galactic_and_separation():
    # Galactic Center in ICRS is approximately RA=266.405 deg, Dec=-28.936 deg -> (l≈0, b≈0)
    gc = vka.SkyCoord([266.405], [-28.936], distance=[8178.0], frame="icrs")
    gal = gc.galactic
    l0 = float(gal.ra.to_numpy()[0])
    b0 = float(gal.dec.to_numpy()[0])
    assert (l0 < 0.2 or l0 > 359.8) and abs(b0) < 0.2

    # Round-trip Galactic -> ICRS
    back = gal.icrs
    np.testing.assert_allclose(back.ra.to_numpy(), [266.405], atol=1e-2)
    np.testing.assert_allclose(back.dec.to_numpy(), [-28.936], atol=1e-2)

    # 3D Cartesian norm matches distance
    x, y, z = gc.cartesian()
    r = float(np.sqrt(x.to_numpy()[0]**2 + y.to_numpy()[0]**2 + z.to_numpy()[0]**2))
    assert abs(r - 8178.0) < 1.0

    # Angular separation & cone search
    stars = vka.SkyCoord([0.0, 0.0, 10.0], [0.0, 1.0, 0.0])
    sep = stars.separation(vka.SkyCoord([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])).to_numpy()
    np.testing.assert_allclose(sep, [0.0, 1.0, 10.0], atol=1e-3)
    mask = stars.cone_search(0.0, 0.0, radius_deg=2.0).to_numpy()
    np.testing.assert_array_equal(mask, [True, True, False])


def test_photometry_cosmology_and_fits(tmp_path):
    # Parallax 100 mas -> 10 pc -> M == m
    d = vka.parallax_to_distance([100.0, 10.0], unit="pc").to_numpy()
    np.testing.assert_allclose(d, [10.0, 100.0], rtol=1e-4)
    abs_m = vka.absolute_magnitude([5.0, 5.0], d).to_numpy()
    np.testing.assert_allclose(abs_m, [5.0, 0.0], atol=1e-3)
    lum = vka.luminosity_solar([4.83]).to_numpy()[0]
    assert abs(float(lum) - 1.0) < 1e-3

    # FlatLambdaCDM at z=1.0 (H0=70, Om0=0.3) -> D_L ≈ 6607 Mpc
    cosmo = vka.FlatLambdaCDM(H0=70.0, Om0=0.3)
    dl = float(cosmo.luminosity_distance([1.0]).to_numpy()[0])
    assert 6550.0 < dl < 6660.0

    # Aitoff projection finite bounds
    ax, ay = vka.aitoff_projection([0.0, 180.0, 359.0], [0.0, 45.0, -45.0])
    assert ax.size == 3 and ay.size == 3

    # Minimal valid FITS round-trip
    hdr = (
        f"{'SIMPLE  =                    T':80s}"
        f"{'BITPIX  =                  -32':80s}"
        f"{'NAXIS   =                    2':80s}"
        f"{'NAXIS1  =                    4':80s}"
        f"{'NAXIS2  =                    3':80s}"
        f"{'END':80s}"
    ).ljust(2880).encode("ascii")
    img_np = np.arange(12, dtype=">f4").reshape(3, 4)
    p = tmp_path / "test.fits"
    p.write_bytes(hdr + img_np.tobytes())
    arr_g, meta = vka.read_fits(p)
    assert meta["NAXIS"] == 2
    np.testing.assert_allclose(arr_g.to_numpy(), img_np.astype(np.float32))


def test_photometry_closed_forms():
    # mu = 5*log10(d/10): 10 pc -> 0, 100 pc -> 5, 1000 pc -> 10
    d = np.array([10.0, 100.0, 1000.0], dtype=np.float32)
    np.testing.assert_allclose(vka.distance_modulus(d).to_numpy(), [0.0, 5.0, 10.0], atol=1e-5)
    np.testing.assert_allclose(vka.distance_modulus(d).to_numpy(),
                               5.0 * np.log10(d / 10.0), atol=1e-5)

    m = np.array([10.0, 12.0], dtype=np.float32)
    dd = np.array([100.0, 1000.0], dtype=np.float32)
    np.testing.assert_allclose(vka.absolute_magnitude(m, dd).to_numpy(),
                               m - 5.0 * np.log10(dd / 10.0), atol=1e-5)


def test_parallax_to_distance_and_units():
    np.testing.assert_allclose(vka.parallax_to_distance([100.0, 10.0]).to_numpy(),
                               [10.0, 100.0], rtol=1e-5)
    ly = vka.parallax_to_distance([100.0], unit="ly").to_numpy()
    np.testing.assert_allclose(ly, [10.0 * 3.261563777], rtol=1e-5)
    with pytest.raises(ValueError):
        vka.parallax_to_distance([1.0], unit="m")


def test_luminosity_solar_anchor():
    # The Sun's absolute magnitude is the zero point by definition.
    np.testing.assert_allclose(vka.luminosity_solar([4.83]).to_numpy(), [1.0], rtol=1e-5)
    # One magnitude brighter is 10^0.4 times more luminous.
    np.testing.assert_allclose(vka.luminosity_solar([3.83]).to_numpy(), [10 ** 0.4], rtol=1e-5)


def test_bp_rp_temperature_matches_relation_and_is_monotonic():
    c = np.array([-0.3, 0.0, 0.8, 1.5, 3.0], dtype=np.float32)
    # Same Ballesteros-style relation the GPU implements, evaluated on the CPU.
    x = np.clip(c, -0.5, 4.5) + 0.5
    expected = 4600.0 * (1.0 / (0.92 * x + 1.7) + 1.0 / (0.92 * x + 0.62))
    np.testing.assert_allclose(vka.bp_rp_to_temperature(c).to_numpy(), expected, rtol=1e-5)
    temps = vka.bp_rp_to_temperature(c).to_numpy()
    assert np.all(np.diff(temps) < 0), "hotter (bluer) colours must give higher temperatures"


def test_aitoff_projection_landmarks():
    x, y = vka.aitoff_projection([0.0], [0.0])
    assert abs(float(x.to_numpy()[0])) < 1e-6 and abs(float(y.to_numpy()[0])) < 1e-6

    # Poles sit at the top/bottom edge, x = 0, |y| = sqrt(2).
    xp, yp = vka.aitoff_projection([0.0, 0.0], [90.0, -90.0])
    np.testing.assert_allclose(xp.to_numpy(), [0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(np.abs(yp.to_numpy()), [np.sqrt(2.0)] * 2, atol=1e-5)

    # East-left convention: mirrored longitudes mirror x.
    xl, _ = vka.aitoff_projection([60.0], [0.0])
    xr, _ = vka.aitoff_projection([-60.0], [0.0])
    np.testing.assert_allclose(xl.to_numpy(), -xr.to_numpy(), atol=1e-5)


def test_angular_separation_landmarks():
    sep = vka.angular_separation([0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
                                 [0.0, 90.0, 180.0], [90.0, 0.0, 0.0])
    # float32 through acos/atan2: ~1e-2 deg of noise at right angles
    np.testing.assert_allclose(sep.to_numpy(), [90.0, 90.0, 180.0], atol=2e-2)
