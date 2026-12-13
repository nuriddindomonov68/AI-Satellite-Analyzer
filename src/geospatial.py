"""Geospatial utilities.

Rasterio is OPTIONAL. If it cannot be imported (e.g. a blocked DLL under Windows
Application Control) GeoTIFF reading is disabled and everything else keeps working.
Affine transforms are handled with plain tuples so coordinate maths never needs rasterio.
"""
from __future__ import annotations

import io
import json
import math
import os
import tempfile
import zipfile
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Optional, Sequence

import numpy as np
from pyproj import Transformer
from shapely.geometry import Polygon, mapping
import shapely

from src.utils import color_for, diagnose_exception

try:  # optional dependency – failures include OSError for blocked DLLs
    import rasterio

    RASTERIO_AVAILABLE = True
    RASTERIO_ERROR: Optional[str] = None
except Exception as _exc:  # noqa: BLE001
    rasterio = None  # type: ignore[assignment]
    RASTERIO_AVAILABLE = False
    RASTERIO_ERROR = diagnose_exception(_exc, "rasterio")


class GeospatialError(RuntimeError):
    """Raised when geospatial processing is impossible or fails."""


@dataclass
class GeoInfo:
    """Georeferencing of a raster.

    transform = (a, b, c, d, e, f) such that  x = a*col + b*row + c,  y = d*col + e*row + f
    (same ordering as rasterio's Affine). Pixel coordinates refer to pixel *corners*
    (col=0,row=0 is the outer top-left corner of the raster).
    """

    crs: str
    transform: tuple[float, float, float, float, float, float]
    width: int
    height: int
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------- transforms
@lru_cache(maxsize=32)
def _transformer(src: str, dst: str) -> Transformer:
    return Transformer.from_crs(src, dst, always_xy=True)


def pixel_to_native(geo: GeoInfo, col: float, row: float) -> tuple[float, float]:
    a, b, c, d, e, f = geo.transform
    return a * col + b * row + c, d * col + e * row + f


def native_to_pixel(geo: GeoInfo, x: float, y: float) -> tuple[float, float]:
    a, b, c, d, e, f = geo.transform
    det = a * e - b * d
    if det == 0:
        raise GeospatialError("Singular affine transform.")
    col = (e * (x - c) - b * (y - f)) / det
    row = (-d * (x - c) + a * (y - f)) / det
    return col, row


def convert_coordinates(x: float, y: float, src_crs: str, dst_crs: str) -> tuple[float, float]:
    """Convert one coordinate pair between CRSs (always x/y = lon/lat order)."""
    try:
        return _transformer(src_crs, dst_crs).transform(x, y)
    except Exception as exc:  # pyproj raises CRSError / ProjError
        raise GeospatialError(f"CRS conversion {src_crs} -> {dst_crs} failed: {exc}") from exc


def pixel_to_lonlat(geo: GeoInfo, col: float, row: float) -> tuple[float, float]:
    x, y = pixel_to_native(geo, col, row)
    return convert_coordinates(x, y, geo.crs, "EPSG:4326")


def lonlat_to_pixel(geo: GeoInfo, lon: float, lat: float) -> tuple[float, float]:
    x, y = convert_coordinates(lon, lat, "EPSG:4326", geo.crs)
    return native_to_pixel(geo, x, y)


def raster_bounds(geo: GeoInfo) -> tuple[float, float, float, float]:
    """(min_x, min_y, max_x, max_y) in the raster's native CRS."""
    corners = [pixel_to_native(geo, c, r) for c, r in
               ((0, 0), (geo.width, 0), (geo.width, geo.height), (0, geo.height))]
    xs, ys = zip(*corners)
    return min(xs), min(ys), max(xs), max(ys)


def footprint_lonlat(geo: GeoInfo) -> Polygon:
    corners = [pixel_to_lonlat(geo, c, r) for c, r in
               ((0, 0), (geo.width, 0), (geo.width, geo.height), (0, geo.height))]
    return Polygon(corners)


def bounds_lonlat(geo: GeoInfo) -> tuple[float, float, float, float]:
    """(min_lon, min_lat, max_lon, max_lat)."""
    return footprint_lonlat(geo).bounds


def utm_epsg_for(lon: float, lat: float) -> int:
    zone = int((lon + 180) // 6) + 1
    zone = min(max(zone, 1), 60)
    return (32600 if lat >= 0 else 32700) + zone


def geometry_area_m2(geom_lonlat: Polygon) -> float:
    """Area in m² of a lon/lat geometry, computed in the local UTM zone."""
    if geom_lonlat.is_empty:
        return 0.0
    c = geom_lonlat.centroid
    tr = _transformer("EPSG:4326", f"EPSG:{utm_epsg_for(c.x, c.y)}")
    projected = shapely.transform(geom_lonlat, lambda c: np.column_stack(tr.transform(c[:, 0], c[:, 1])))
    return float(projected.area)


def pixel_area_m2(geo: GeoInfo) -> float:
    """Ground area (m²) of one pixel at the raster centre."""
    cc, cr = geo.width / 2, geo.height / 2
    poly = Polygon([pixel_to_lonlat(geo, c, r) for c, r in
                    ((cc, cr), (cc + 1, cr), (cc + 1, cr + 1), (cc, cr + 1))])
    return geometry_area_m2(poly)


# ------------------------------------------------------------------ geometry
def polygon_pixels_to_lonlat(points: Sequence[Sequence[float]], geo: GeoInfo) -> Polygon:
    if len(points) < 3:
        raise GeospatialError("A polygon needs at least 3 points.")
    poly = Polygon([pixel_to_lonlat(geo, x, y) for x, y in points])
    return poly if poly.is_valid else poly.buffer(0)


def build_feature_collection(records: Sequence[dict], geo: GeoInfo, layer: str) -> dict:
    """Convert pixel-space records (with 'polygon_px') to a WGS84 GeoJSON FeatureCollection."""
    features = []
    for i, rec in enumerate(records):
        try:
            poly = polygon_pixels_to_lonlat(rec["polygon_px"], geo)
        except GeospatialError:
            continue
        if poly.is_empty:
            continue
        props = {k: v for k, v in rec.items()
                 if k not in ("polygon_px", "bbox_px", "class_id")
                 and isinstance(v, (str, int, float, bool))}
        props.update(id=i, layer=layer, area_m2=round(geometry_area_m2(poly), 2),
                     color=color_for(str(rec.get("label", layer))))
        features.append({"type": "Feature", "properties": props, "geometry": mapping(poly)})
    return {"type": "FeatureCollection", "features": features}


def feature_collection_to_json(fc: dict) -> str:
    return json.dumps(fc, indent=2)


def export_shapefile_zip(fc: dict) -> bytes:
    """Return a zipped ESRI Shapefile (needs geopandas + pyogrio/fiona)."""
    if not fc.get("features"):
        raise GeospatialError("No features to export.")
    try:
        import geopandas as gpd
    except Exception as exc:  # noqa: BLE001
        raise GeospatialError(diagnose_exception(exc, "geopandas")) from exc
    gdf = gpd.GeoDataFrame.from_features(fc["features"], crs="EPSG:4326")
    gdf = gdf.rename(columns={c: c[:10] for c in gdf.columns if c != "geometry"})
    with tempfile.TemporaryDirectory() as tmp:
        try:
            gdf.to_file(os.path.join(tmp, "features.shp"), driver="ESRI Shapefile")
        except Exception as exc:  # noqa: BLE001
            raise GeospatialError(f"Shapefile export is not supported here: {exc}") from exc
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for name in sorted(os.listdir(tmp)):
                zf.write(os.path.join(tmp, name), name)
        return buf.getvalue()


# --------------------------------------------------------------------- GeoTIFF
def read_geotiff_bytes(data: bytes) -> tuple[np.ndarray, Optional[GeoInfo]]:
    """Read a (Geo)TIFF from bytes -> (H,W,C array, GeoInfo or None if not georeferenced)."""
    if not RASTERIO_AVAILABLE:
        raise GeospatialError(RASTERIO_ERROR or "rasterio is not installed.")
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        with rasterio.open(tmp_path) as ds:
            bands = min(ds.count, 3) if ds.count >= 3 else 1
            arr = np.moveaxis(ds.read(list(range(1, bands + 1))), 0, -1)
            if ds.crs is None:
                return arr, None
            geo = GeoInfo(
                crs=ds.crs.to_string(), transform=tuple(ds.transform)[:6],  # type: ignore[arg-type]
                width=ds.width, height=ds.height,
                metadata={"bands": ds.count, "dtype": str(ds.dtypes[0]), "driver": ds.driver,
                          "nodata": ds.nodata, "resolution": tuple(ds.res)})
            return arr, geo
    except GeospatialError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise GeospatialError(f"Could not read GeoTIFF: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def georeference_status(geo: Optional[GeoInfo]) -> str:
    if geo is None:
        return ("No georeferencing found. Results are shown in image (pixel) space only; "
                "geographic positions require georeferenced imagery such as a GeoTIFF with a CRS.")
    return f"Georeferenced · {geo.crs}"
