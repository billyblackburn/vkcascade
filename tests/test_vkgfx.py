"""Tests for vkgfx raster primitives."""
import numpy as np
import pytest

import vkgfx


def _rgb(canvas):
    return canvas.to_numpy()[..., :3]


def test_rect_covers_exact_region():
    c = vkgfx.Canvas(64, 32, bg=0)
    c.rect(8, 4, 10, 6, 0xFF0000)
    px = _rgb(c)
    assert tuple(px[4, 8]) == (255, 0, 0)
    assert tuple(px[9, 17]) == (255, 0, 0)
    assert tuple(px[10, 18]) == (0, 0, 0)
    assert tuple(px[3, 8]) == (0, 0, 0)
    assert int((px != 0).any(axis=2).sum()) == 60


def test_frame_outline_is_hollow():
    c = vkgfx.Canvas(40, 40, bg=0)
    c.frame(5, 5, 34, 34, 0x00FF00, width=2)
    px = _rgb(c)
    assert tuple(px[5, 5]) == (0, 255, 0)
    assert tuple(px[20, 20]) == (0, 0, 0)
    assert int((px != 0).any(axis=2).sum()) == 4 * 30 * 2 - 4 * 2 * 2


def test_line_reaches_both_endpoints():
    c = vkgfx.Canvas(100, 100, bg=0)
    c.line([(10.0, 20.0), (90.0, 80.0)], 0x0000FF, width=2)
    px = _rgb(c)
    assert px[18:24, 8:14].any()
    assert px[78:84, 88:94].any()
    ys, xs = np.nonzero(px.any(axis=2))
    assert xs.min() >= 9 and xs.max() <= 91
    assert ys.min() >= 19 and ys.max() <= 81


def test_polyline_matches_line():
    a = vkgfx.Canvas(80, 80, bg=0)
    a.polyline(np.array([1.0, 40.0, 79.0]), np.array([1.0, 78.0, 1.0]), 0xFFFFFF)
    b = vkgfx.Canvas(80, 80, bg=0)
    b.line([(1.0, 1.0), (40.0, 78.0), (79.0, 1.0)], 0xFFFFFF)
    assert np.array_equal(_rgb(a), _rgb(b))


def test_heatmap_maps_values_to_lut():
    c = vkgfx.Canvas(8, 8, bg=0)
    data = np.array([[0.0, 1.0], [0.5, 0.25]], dtype=np.float32)
    c.heatmap(data, 0, 0, 8, 8, ["#000000", "#ff0000"], vmin=0.0, vmax=1.0)
    px = _rgb(c)
    assert tuple(px[0, 0]) == (0, 0, 0)
    assert tuple(px[0, 7]) == (255, 0, 0)
    mid = px[7, 0]
    assert 100 <= mid[0] <= 155


def test_parse_color_forms():
    assert vkgfx.parse_color("#ff8000") == 0xFF8000
    assert vkgfx.parse_color("#f80") == 0xFF8800
    assert vkgfx.parse_color((1, 2, 3)) == 0x010203
    assert vkgfx.parse_color(0x00FF00) == 0x00FF00


def test_stream_plots_device_ring_buffer():
    import vknumbers as vnp

    c = vkgfx.Canvas(40, 10, bg=0)
    hist = vnp.array(np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32))
    c.stream(hist, 0, 4, 0, 0, 40, 10, 0xFFFFFF, 0.0, 3.0)
    px = c.to_numpy()[..., 0]
    assert px[9, 0] > 200          # vmin at the bottom left
    assert px[0, 39] > 200         # vmax at the top right
    assert (px > 0).sum() >= 40    # a connected trace, not four dots


def test_stream_wraps_ring_start():
    import vknumbers as vnp

    c = vkgfx.Canvas(20, 10, bg=0)
    hist = vnp.array(np.array([9.0, 9.0, 1.0, 2.0, 3.0], dtype=np.float32))
    c.stream(hist, 2, 3, 0, 0, 20, 10, 0xFFFFFF, 0.0, 3.0)
    px = c.to_numpy()[..., 0]
    assert px[7, 0] > 200 and px[0, 19] > 200
    assert (px > 0).sum() >= 15


def test_density_counts_peak_and_scale():
    c = vkgfx.Canvas(8, 8, bg=0)
    xs = np.array([0.0, 0.0, 0.0, 4.0], dtype=np.float32)
    ys = np.array([0.0, 0.0, 0.0, 4.0], dtype=np.float32)
    peak = c.density(xs, ys, 0, 0, 8, 8, ["#000000", "#ffffff"],
                     log_scale=False, x_range=(0.0, 4.0), y_range=(0.0, 4.0))
    px = c.to_numpy()[..., 0]
    assert peak == 3
    assert px[7, 0] >= 250          # three coincident points
    assert 80 <= px[0, 7] <= 90     # one point, one third of the peak
    assert int(px[1:-1, 1:-1].sum()) == 0


def test_density_accepts_packed_lut():
    c = vkgfx.Canvas(9, 9, bg=0)
    lut = np.array([0x00000000] * 255 + [0xFF0000FF], dtype=np.uint32)  # AABBGGRR
    xs = np.array([1.0], dtype=np.float32)
    ys = np.array([1.0], dtype=np.float32)
    c.density(xs, ys, 0, 0, 9, 9, lut, log_scale=False,
              x_range=(0.0, 2.0), y_range=(0.0, 2.0))
    assert tuple(c.to_numpy()[4, 4, :3]) == (255, 0, 0)


def test_vkplot_gpu_backend_matches_shape_and_ink():
    import vkplot

    xs = np.linspace(0.0, 10.0, 5000)
    ys = np.sin(xs) + 0.2 * np.sin(9.0 * xs)
    pil = vkplot.line_chart([(xs, ys, "sine")], width=600, height=280)
    gpu = vkplot.line_chart([(xs, ys, "sine")], width=600, height=280, backend="gpu")
    assert gpu.size == pil.size

    def ink(img):
        a = np.asarray(img.convert("RGB"), dtype=np.int16)
        return (a.sum(axis=2) != a[0, 0].sum()).sum()

    assert ink(gpu) > 0
    assert abs(ink(gpu) - ink(pil)) / max(1, ink(pil)) < 0.15


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))


def test_rect_is_clipped_and_never_wraps():
    """A rect hanging off the left edge used to paint the end of the previous row."""
    c = vkgfx.Canvas(16, 16, bg=0)
    c.rect(-4, 0, 8, 4, 0xFF0000)
    px = _rgb(c)
    assert (px[0, :4, 0] > 0).all()
    assert (px[0, 12:, 0] == 0).all(), "negative x wrapped into the row end"
    assert (px[15, :, 0] == 0).all()

    # A rect taller than the canvas must not run past the framebuffer.
    c = vkgfx.Canvas(16, 16, bg=0)
    c.rect(0, 14, 16, 8, 0x00FF00)
    px = _rgb(c)
    assert (px[14:, :, 1] > 0).all()
    assert (px[:14, :, 1] == 0).all()


def test_rect_entirely_outside_is_a_noop():
    c = vkgfx.Canvas(8, 8, bg=0)
    c.rect(20, 20, 4, 4, 0xFFFFFF)
    c.rect(-10, -10, 4, 4, 0xFFFFFF)
    assert _rgb(c).sum() == 0


def test_one_pixel_line_lands_on_its_own_row():
    """`thick / 2` biased a 1px stroke half a pixel up and left."""
    c = vkgfx.Canvas(16, 16, bg=0)
    c.line([(0.0, 8.0), (15.0, 8.0)], 0x00FF00)
    px = _rgb(c)
    assert (px[8, :, 1] > 0).any(), "line missing from its row"
    assert (px[7, :, 1] == 0).all(), "line drew one row too high"

    wide = vkgfx.Canvas(16, 16, bg=0)
    wide.line([(0.0, 8.0), (15.0, 8.0)], 0x00FF00, width=3)
    wpx = _rgb(wide)
    rows = [r for r in range(16) if (wpx[r, :, 1] > 0).any()]
    assert rows == [7, 8, 9], f"3px stroke should be centred on row 8, got {rows}"


def test_line_covers_every_pixel_of_its_span():
    """Truncating `dx * k / steps` dropped samples: the driver computes the
    division as a reciprocal multiply, so the value lands just below the exact
    integer and truncation loses a pixel (sometimes the endpoint itself)."""
    for end in range(1, 25):
        c = vkgfx.Canvas(64, 8, bg=0)
        c.line([(0.0, 4.0), (float(end), 4.0)], 0x00FF00)
        cols = np.argwhere(_rgb(c)[4, :, 1] > 0).ravel().tolist()
        assert cols == list(range(end + 1)), f"line of length {end} drew {cols}"


def test_diagonal_line_reaches_the_far_corner():
    c = vkgfx.Canvas(16, 16, bg=0)
    c.line([(0.0, 0.0), (15.0, 15.0)], 0x00FF00)
    pts = np.argwhere(_rgb(c)[:, :, 1] > 0)
    assert len(pts) == 16
    assert tuple(pts[0]) == (0, 0) and tuple(pts[-1]) == (15, 15)


def test_line_is_direction_independent():
    forward = vkgfx.Canvas(20, 20, bg=0)
    forward.line([(2.0, 2.0), (17.0, 9.0)], 0x00FF00)
    backward = vkgfx.Canvas(20, 20, bg=0)
    backward.line([(17.0, 9.0), (2.0, 2.0)], 0x00FF00)
    assert np.array_equal(_rgb(forward), _rgb(backward))


def test_zero_sized_canvas_is_a_clear_error():
    import pytest

    with pytest.raises(ValueError, match="must be positive"):
        vkgfx.Canvas(0, 0)


def test_one_pixel_canvas_works():
    c = vkgfx.Canvas(1, 1, bg=0)
    c.rect(0, 0, 1, 1, 0xFF0000)
    assert int(_rgb(c)[0, 0, 0]) == 255
