import numpy as np
import vkdataframes as vpd
import vkmaps as gv


def test_vkmaps_crs_points_and_choropleth_polygons():
    # Raw WGS84 (lon, lat) points auto-projected to Web Mercator on GPU
    df = vpd.DataFrame({
        "lon": np.array([-73.99, -73.98, -73.97, -73.96], dtype=np.float32),
        "lat": np.array([ 40.75,  40.76,  40.77,  40.78], dtype=np.float32),
    })
    pts = gv.Points(df, ["lon", "lat"], crs="EPSG:4326")
    # Projected coordinates should be in Web Mercator meters (~ -8.23e6, 4.97e6)
    xs = pts.data["lon"].to_numpy()
    ys = pts.data["lat"].to_numpy()
    assert xs.min() < -8.0e6 and ys.min() > 4.9e6

    zones = {
        "Midtown": [(-74.002, 40.748), (-73.967, 40.748), (-73.961, 40.768), (-73.993, 40.768)],
        "UES":     [(-73.973, 40.764), (-73.944, 40.764), (-73.941, 40.785), (-73.959, 40.785)],
    }
    choropleth = gv.Polygons(zones, values={"Midtown": 14.5, "UES": 12.1}, crs="EPSG:4326").opts(
        width=240, height=200, title="NYC Choropleth"
    )
    img = choropleth.render()
    assert img.size == (240, 200 + 28)

    # Overlay datashaded GPU points + Polygons (inherits title from choropleth)
    combo = (gv.datashade(pts) * choropleth).opts(width=240, height=200)
    assert combo.render().size == (240, 200 + 28)
    assert gv.tile_sources.CartoDark.source == "carto_dark"
    assert gv.tile_sources.EsriImagery.source == "esri_imagery"


def test_points_render_with_degenerate_extents():
    """A single point, or points on one latitude, used to raise from the
    histogram kernel (zero-height range) and then lose the edge point."""
    for lon, lat, label in (
        ([0.0], [0.0], "single point"),
        ([-1.0, 0.0, 1.0], [0.0, 0.0, 0.0], "flat latitude"),
        ([0.0, 0.0], [-1.0, 1.0], "flat longitude"),
    ):
        df = vpd.DataFrame({"lon": np.array(lon, dtype=np.float32),
                            "lat": np.array(lat, dtype=np.float32)})
        img = gv.Points(df, ["lon", "lat"], crs="EPSG:4326").opts(width=80, height=60).render()
        assert img.size == (80, 60), label
