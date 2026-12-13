"""Folium map builder. Only meaningful for georeferenced imagery."""
from __future__ import annotations

from typing import Mapping, Optional

import folium
import numpy as np
from folium.raster_layers import ImageOverlay
from shapely.geometry import mapping

from src import geospatial
from src.geospatial import GeoInfo

ESRI_IMAGERY = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


def build_map(geo: GeoInfo, preview_rgb: Optional[np.ndarray] = None,
              layers: Optional[Mapping[str, dict]] = None, overlay_opacity: float = 0.7) -> folium.Map:
    """Interactive map with the image footprint, optional image overlay and GeoJSON layers.

    The overlay is placed using the footprint's WGS84 bounding box; for rotated or strongly
    projected rasters this is an approximation, while the vector layers remain exact.
    """
    footprint = geospatial.footprint_lonlat(geo)
    min_lon, min_lat, max_lon, max_lat = footprint.bounds
    fmap = folium.Map(location=[(min_lat + max_lat) / 2, (min_lon + max_lon) / 2], zoom_start=16,
                      tiles=None, control_scale=True, max_zoom=22)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap", max_zoom=22).add_to(fmap)
    folium.TileLayer(ESRI_IMAGERY, name="Esri World Imagery", attr="Esri, Maxar, Earthstar Geographics",
                     max_zoom=22).add_to(fmap)

    footprint_group = folium.FeatureGroup(name="Image footprint", show=True)
    folium.GeoJson({"type": "Feature", "properties": {"name": "Image footprint", "crs": geo.crs},
                    "geometry": mapping(footprint)},
                   style_function=lambda _f: {"color": "#ffffff", "weight": 2, "fill": False, "dashArray": "6"},
                   tooltip=f"Image footprint ({geo.crs})").add_to(footprint_group)
    footprint_group.add_to(fmap)

    if preview_rgb is not None:
        group = folium.FeatureGroup(name="Analysed image", show=True)
        ImageOverlay(image=preview_rgb, bounds=[[min_lat, min_lon], [max_lat, max_lon]],
                     opacity=overlay_opacity).add_to(group)
        group.add_to(fmap)

    for name, fc in (layers or {}).items():
        feats = fc.get("features", [])
        if not feats:
            continue
        fields = [k for k in feats[0]["properties"] if k != "color"]
        group = folium.FeatureGroup(name=f"{name} ({len(feats)})", show=True)
        folium.GeoJson(
            fc, style_function=lambda f: {"color": f["properties"].get("color", "#00e5ff"),
                                          "weight": 2, "fillOpacity": 0.25},
            tooltip=folium.GeoJsonTooltip(fields=fields[:3]),
            popup=folium.GeoJsonPopup(fields=fields, labels=True)).add_to(group)
        group.add_to(fmap)

    fmap.fit_bounds([[min_lat, min_lon], [max_lat, max_lon]])
    folium.LayerControl(collapsed=False).add_to(fmap)
    return fmap
