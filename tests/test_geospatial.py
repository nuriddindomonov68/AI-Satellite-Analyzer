import json

import numpy as np
import pytest

from src import geospatial as g
from src.utils import diagnose_exception

# UTM zone 42N (Tashkent region), 10 m pixels, north-up
UTM = g.GeoInfo("EPSG:32642", (10.0, 0.0, 400000.0, 0.0, -10.0, 4540000.0), 200, 100)
WGS = g.GeoInfo("EPSG:4326", (0.0001, 0.0, 69.0, 0.0, -0.0001, 41.0), 1000, 1000)
SQUARE = [(0, 0), (100, 0), (100, 100), (0, 100)]


def test_pixel_to_native_and_back():
    assert g.pixel_to_native(UTM, 0, 0) == (400000.0, 4540000.0)
    x, y = g.pixel_to_native(UTM, 10, 20)
    assert (x, y) == (400100.0, 4539800.0)
    col, row = g.native_to_pixel(UTM, x, y)
    assert (col, row) == (pytest.approx(10), pytest.approx(20))


def test_pixel_to_lonlat_utm_is_plausible():
    lon, lat = g.pixel_to_lonlat(UTM, 0, 0)
    assert 66 < lon < 72 and 40 < lat < 42


def test_lonlat_roundtrip():
    lon, lat = g.pixel_to_lonlat(UTM, 50.5, 30.25)
    col, row = g.lonlat_to_pixel(UTM, lon, lat)
    assert (col, row) == (pytest.approx(50.5, abs=1e-4), pytest.approx(30.25, abs=1e-4))


def test_wgs84_identity_conversion():
    assert g.pixel_to_lonlat(WGS, 100, 200) == (pytest.approx(69.01), pytest.approx(40.98))
    assert g.convert_coordinates(69.0, 41.0, "EPSG:4326", "EPSG:4326") == (69.0, 41.0)


def test_bad_crs_raises():
    with pytest.raises(g.GeospatialError):
        g.convert_coordinates(0, 0, "EPSG:4326", "NOT_A_CRS")


def test_raster_bounds():
    assert g.raster_bounds(UTM) == (400000.0, 4539000.0, 402000.0, 4540000.0)
    min_lon, min_lat, max_lon, max_lat = g.bounds_lonlat(UTM)
    assert min_lon < max_lon and min_lat < max_lat


def test_utm_zone_selection():
    assert g.utm_epsg_for(69.2, 41.3) == 32642
    assert g.utm_epsg_for(-58.4, -34.6) == 32721


def test_area_utm_square_is_one_km2():
    fc = g.build_feature_collection([{"label": "building", "polygon_px": SQUARE}], UTM, "t")
    assert fc["features"][0]["properties"]["area_m2"] == pytest.approx(1_000_000, rel=1e-3)


def test_area_degrees_raster_uses_projected_metres():
    sq = [(0, 0), (10, 0), (10, 10), (0, 10)]  # 0.001° x 0.001° at lat ~41
    area = g.build_feature_collection([{"label": "x", "polygon_px": sq}], WGS, "t")["features"][0]["properties"]["area_m2"]
    assert 9_000 < area < 9_700


def test_pixel_area():
    assert g.pixel_area_m2(UTM) == pytest.approx(100.0, rel=1e-3)


def test_geojson_structure_and_properties():
    recs = [{"label": "small vehicle", "confidence": 0.9, "class_id": 1, "polygon_px": [(1, 1), (5, 1), (5, 4), (1, 4)],
             "bbox_px": [1, 1, 5, 4]}]
    fc = g.build_feature_collection(recs, UTM, "detections")
    parsed = json.loads(g.feature_collection_to_json(fc))
    f = parsed["features"][0]
    assert parsed["type"] == "FeatureCollection" and f["geometry"]["type"] == "Polygon"
    ring = f["geometry"]["coordinates"][0]
    assert ring[0] == ring[-1]
    assert all(-180 <= lon <= 180 and -90 <= lat <= 90 for lon, lat in ring)
    assert f["properties"]["label"] == "small vehicle" and f["properties"]["confidence"] == 0.9
    assert "polygon_px" not in f["properties"] and "bbox_px" not in f["properties"]


def test_degenerate_polygon_is_skipped():
    fc = g.build_feature_collection([{"label": "x", "polygon_px": [(0, 0), (1, 1)]}], UTM, "t")
    assert fc["features"] == []


def test_shapefile_zip():
    pytest.importorskip("geopandas")
    fc = g.build_feature_collection([{"label": "building", "polygon_px": SQUARE}], UTM, "t")
    try:
        data = g.export_shapefile_zip(fc)
    except g.GeospatialError as exc:
        pytest.skip(str(exc))
    import io, zipfile
    names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    assert "features.shp" in names and "features.dbf" in names


def test_shapefile_empty_raises():
    with pytest.raises(g.GeospatialError):
        g.export_shapefile_zip({"type": "FeatureCollection", "features": []})


def test_status_message_without_geo():
    assert "pixel" in g.georeference_status(None).lower()
    assert "EPSG:32642" in g.georeference_status(UTM)


def test_blocked_dll_diagnostic():
    msg = diagnose_exception(ImportError("DLL load failed while importing _base: Application Control policy blocked this file."), "rasterio")
    assert "does NOT bypass" in msg and "rasterio" in msg


def test_read_geotiff_when_rasterio_unavailable(monkeypatch):
    monkeypatch.setattr(g, "RASTERIO_AVAILABLE", False)
    monkeypatch.setattr(g, "RASTERIO_ERROR", "blocked")
    with pytest.raises(g.GeospatialError):
        g.read_geotiff_bytes(b"123")


@pytest.mark.skipif(not g.RASTERIO_AVAILABLE, reason="rasterio unavailable")
def test_geotiff_roundtrip(tmp_path):
    import rasterio
    from rasterio.transform import from_origin
    p = tmp_path / "t.tif"
    data = (np.random.default_rng(1).random((3, 64, 64)) * 255).astype("uint8")
    with rasterio.open(p, "w", driver="GTiff", height=64, width=64, count=3, dtype="uint8",
                       crs="EPSG:32642", transform=from_origin(400000, 4540000, 10, 10)) as ds:
        ds.write(data)
    arr, geo = g.read_geotiff_bytes(p.read_bytes())
    assert arr.shape == (64, 64, 3) and geo is not None
    assert geo.crs.endswith("32642") and geo.transform[:3] == (10.0, 0.0, 400000.0)
    from src import image_processor as ip
    img = ip.load_image("t.tif", p.read_bytes())
    assert img.geo is not None and img.rgb.shape == (64, 64, 3)


@pytest.mark.skipif(not g.RASTERIO_AVAILABLE, reason="rasterio unavailable")
def test_plain_tiff_without_crs_has_no_geo(tmp_path):
    import rasterio
    p = tmp_path / "n.tif"
    with rasterio.open(p, "w", driver="GTiff", height=40, width=40, count=1, dtype="uint8") as ds:
        ds.write(np.zeros((1, 40, 40), "uint8"))
    arr, geo = g.read_geotiff_bytes(p.read_bytes())
    assert geo is None


def test_map_builds_with_layers_and_footprint():
    pytest.importorskip("folium")
    from src import map_visualizer, segmentation, image_processor as ip
    import config
    rgb = ip.create_sample_image(256)
    mask = segmentation.heuristic_landcover(rgb)
    recs = segmentation.mask_to_polygons(mask, config.LANDCOVER_CLASSES)
    geo = g.GeoInfo("EPSG:32642", (1.0, 0.0, 400000.0, 0.0, -1.0, 4540000.0), 256, 256)
    fc = g.build_feature_collection(recs, geo, "land_cover")
    assert fc["features"]
    html = map_visualizer.build_map(geo, rgb, {"Land cover": fc, "Empty": {"features": []}}).get_root().render()
    assert "Image footprint" in html and "Land cover" in html and "Esri World Imagery" in html
