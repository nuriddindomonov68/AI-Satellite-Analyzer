# 🛰️ AI Satellite Image Analyzer

A Streamlit application that analyses satellite / aerial imagery with computer vision and geospatial tooling:
YOLOv8 object detection, land-cover segmentation, GeoTIFF-aware coordinates, GeoJSON/Shapefile export and an
interactive Folium map.

## Features (all implemented)
- Upload PNG / JPG / JPEG / GeoTIFF, validation (type, size, pixel limits), channel handling (gray, RGBA, multi-band, 16-bit), resizing, normalisation, previews.
- **Object detection** with Ultralytics YOLOv8 (default: oriented-box model trained on DOTAv1 aerial data), confidence slider, boxes + class + score, CSV / JSON results.
- **Segmentation:** colour-rule land-cover heuristic (vegetation, water); U-Net (PyTorch) with checkpoint loading, tiled inference and a training script.
- **Geospatial:** GeoTIFF metadata/CRS/bounds, pixel↔geographic conversion, CRS conversion, GeoJSON, zipped Shapefile, areas in m² computed in the local UTM zone.
- **Interactive map:** footprint, image overlay, detection and land-cover layers, popups, layer control, Esri imagery / OSM basemaps (need internet).
- **Dashboard:** sidebar navigation, before/after comparison, statistics charts, downloads, processing time, diagnostics page.
- **Windows-safe:** Rasterio is optional; a blocked DLL produces a clear diagnostic and disables only GeoTIFF support.

## Architecture
```
AI-Satellite-Analyzer/
├── app.py                 Streamlit dashboard
├── config.py              paths, limits, class lists, model allow-list
├── train.py               U-Net training CLI
├── make_sample.py         writes a synthetic demo image
├── requirements.txt / requirements-geo.txt
├── src/
│   ├── image_processor.py load/validate/resize/normalise/preview
│   ├── detection.py       YOLOv8 wrapper, weight resolution, drawing
│   ├── segmentation.py    heuristic + U-Net, training, vectorisation
│   ├── geospatial.py      GeoInfo, transforms, GeoJSON, shapefile, optional rasterio
│   ├── map_visualizer.py  Folium map
│   ├── metrics.py         detection stats, IoU/Dice/accuracy, class areas
│   └── utils.py           logging, timer, colours, dependency diagnostics
├── models/  data/{input,output,sample}/  assets/  tests/
```

## Installation (Windows 10/11, Python 3.11, PowerShell)
```powershell
cd AI-Satellite-Analyzer
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-geo.txt     # optional: GeoTIFF support (rasterio)
```
If `Activate.ps1` is refused by PowerShell's execution policy, skip activation and prefix commands with
`.\.venv\Scripts\python.exe -m`, e.g. `.\.venv\Scripts\python.exe -m streamlit run app.py`.

If `pip install -r requirements-geo.txt` succeeds but importing rasterio fails with
*"DLL load failed … Application Control policy blocked this file"*, the app still runs; open **Diagnostics**
in the sidebar for the message. The app does not and will not bypass the policy – ask your administrator to allow
the file or run without GeoTIFF support.

## Usage
```powershell
streamlit run app.py        # opens http://localhost:8501
python make_sample.py       # optional: writes data/sample/synthetic_sample.png
```
1. Upload an image (or click **Use synthetic sample**). 2. Adjust settings in the sidebar. 3. Click **Run analysis**.
4. Explore *Comparison / Statistics / Map / Export / Model info*. Results are also saved to `data/output/`.

The first detection run downloads the selected YOLO weights (needs internet) into `models/`. You can also place
weights there manually or enter a local path.

## Testing
```powershell
python -m pytest -v
```
Tests need neither internet nor model weights. GeoTIFF tests are skipped if rasterio is unavailable.

## Model information
| Component | Kind | Notes |
|---|---|---|
| YOLOv8-OBB (`yolov8n/s-obb.pt`) | Pretrained, DOTAv1 | Aerial classes: plane, ship, storage tank, ball/tennis/basketball courts, harbor, bridge, **small/large vehicle**, helicopter, roundabout, swimming pool, … **No buildings or roads.** |
| YOLOv8n (`yolov8n.pt`) | Pretrained, COCO | Ground-level photos; poor on top-down imagery. |
| Heuristic land cover | Colour rules (not ML) | Vegetation (Excess-Green) and water (blue dominance). Sensitive to lighting/sensor. |
| U-Net | Architecture only | **No pretrained weights are provided.** Train with `train.py`; checkpoint status is `trained` only if produced by the trainer. A *demonstration* option (random weights) exists solely to test the pipeline and is flagged as meaningless. |

Training data layout: `images/*.png|jpg` and `masks/*.png` (same stem, pixel value = class id from `config.LANDCOVER_CLASSES`):
```powershell
python train.py --images data\train\images --masks data\train\masks --epochs 30
```

## Dataset information
No dataset is bundled. The sample image is synthetic. Suggested public datasets for training buildings/roads/land cover:
SpaceNet, DeepGlobe Land Cover, LoveDA, Inria Aerial Image Labeling, DOTA (detection). Check each license.

## Limitations
- Buildings and roads are **not** detected without a U-Net you train; the heuristic only finds vegetation and water.
- Detection runs on the (optionally downscaled) full image without tiling; very large scenes lose small objects. Raise *Inference size* / *Max processing size* or crop first.
- Georeferenced outputs require a GeoTIFF with a CRS and a working rasterio. PNG/JPG results stay in pixel space.
- The map overlay uses the footprint's bounding box (approximate for rotated rasters); vector layers are exact. Basemaps need internet.
- Only the first three bands of multispectral rasters are used; no spectral indices (NDVI) yet.
- Areas come from pixel polygons (approximate for small features).

## Future improvements
Tiled/overlapping inference with NMS merge, NDVI/NDWI for multispectral data, bundled evaluation on a public dataset, polygon-level building/road extraction, batch processing, change detection between dates.
