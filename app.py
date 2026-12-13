"""AI Satellite Image Analyzer – Streamlit dashboard.  Run:  streamlit run app.py"""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import config
from src import detection, geospatial, map_visualizer, metrics, segmentation, utils
from src import image_processor as ip

st.set_page_config(page_title="AI Satellite Image Analyzer", page_icon="🛰️", layout="wide")
st.markdown("""
<style>
.hero{background:linear-gradient(135deg,#0b1d3a 0%,#123c69 60%,#1b6ca8 100%);padding:1.4rem 1.8rem;
      border-radius:14px;color:#fff;margin-bottom:1rem}
.hero h1{margin:0;font-size:1.9rem;color:#fff}.hero p{margin:.3rem 0 0;opacity:.85}
div[data-testid="stMetric"]{background:rgba(120,140,170,.12);border:1px solid rgba(120,140,170,.25);
      padding:.7rem 1rem;border-radius:12px}
.badge{display:inline-block;padding:.15rem .6rem;border-radius:999px;font-size:.78rem;font-weight:600;margin-right:.4rem}
.b-ok{background:#14532d;color:#bbf7d0}.b-warn{background:#713f12;color:#fde68a}.b-bad{background:#7f1d1d;color:#fecaca}
</style>""", unsafe_allow_html=True)

SEG_HEUR = "Heuristic land cover (colour rules, not ML)"
SEG_UNET = "U-Net checkpoint (local file)"
SEG_DEMO = "U-Net demonstration (UNTRAINED – pipeline test only)"

SEG_OFF = "Off"


def show_table(rows: list[dict], digits: int = 2) -> None:
    """Render results as HTML, avoiding Streamlit's pandas/Arrow dataframe conversion."""
    if not rows:
        st.info("No data to display.")
        return
    columns = list(rows[0].keys())
    def fmt(value):
        return f"{value:.{digits}f}" if isinstance(value, float) else str(value)
    head = "".join(f"<th>{c.replace('_', ' ').title()}</th>" for c in columns)
    body = "".join("<tr>" + "".join(f"<td>{fmt(row.get(c, ''))}</td>" for c in columns) + "</tr>"
                   for row in rows)
    st.markdown("<div style='overflow-x:auto'><table style='width:100%;border-collapse:collapse'>"
                f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>",
                unsafe_allow_html=True)



@st.cache_data(show_spinner=False, max_entries=4)
def cached_load(name: str, data: bytes) -> ip.ImageData:
    return ip.load_image(name, data)


def sidebar() -> tuple[str, dict]:
    s: dict = {}
    with st.sidebar:
        st.markdown("### 🛰️ Satellite Analyzer")
        page = st.radio("Navigation", ["Analysis", "Diagnostics", "About"], label_visibility="collapsed")
        if page == "Analysis":
            st.divider()
            st.markdown("**Analysis settings**")
            s["run_detection"] = st.checkbox("Object detection (YOLOv8)", True)
            s["yolo_model"] = st.selectbox("YOLO model", list(config.YOLO_MODELS),
                                           format_func=lambda k: config.YOLO_MODELS[k])
            custom = st.text_input("…or local weights path (.pt)", "", help="Only use files you trust.")
            if custom.strip():
                s["yolo_model"] = custom.strip()
            s["conf"] = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
            s["imgsz"] = st.select_slider("Inference size (px)", [640, 1024, 1280, 1600, 2048], 1024)
            s["seg_mode"] = st.selectbox("Segmentation", [SEG_HEUR, SEG_UNET, SEG_DEMO, SEG_OFF])
            s["ckpt"] = None
            if s["seg_mode"] == SEG_UNET:
                ckpts = sorted(p.name for ext in ("*.pth", "*.ckpt") for p in config.MODELS_DIR.glob(ext))
                if ckpts:
                    s["ckpt"] = str(config.MODELS_DIR / st.selectbox("Checkpoint", ckpts))
                else:
                    st.warning("No .pth/.ckpt in models/. Train one with train.py.")
            s["alpha"] = st.slider("Overlay opacity", 0.1, 0.9, 0.45, 0.05)
            s["max_side"] = st.select_slider("Max processing size (px)", [1024, 1536, 2048, 3072, 4096], 2048)
    return page, s


def get_image() -> ip.ImageData | None:
    left, right = st.columns([3, 1])
    up = left.file_uploader("Upload a satellite / aerial image", type=[e.lstrip(".") for e in sorted(config.SUPPORTED_EXTENSIONS)])
    right.write("")
    right.write("")
    if right.button("Use synthetic sample", use_container_width=True):
        st.session_state["sample"] = True
    if up is not None:
        st.session_state["sample"] = False
        try:
            return cached_load(up.name, up.getvalue())
        except ip.ImageValidationError as exc:
            st.error(f"Invalid image: {exc}")
            return None
    if st.session_state.get("sample"):
        rgb = ip.create_sample_image()
        st.caption("Synthetic demo scene (artificial, not real satellite data).")
        return ip.ImageData(rgb=rgb, name="synthetic_sample.png", source_format="PNG (synthetic)")
    return None


def run_analysis(img: ip.ImageData, s: dict) -> dict:
    res: dict = {"warnings": [], "settings": s, "name": img.name}
    with utils.timer() as total:
        work, scale = ip.resize_image(img.rgb, s["max_side"])
        dets: list[detection.Detection] = []
        if s["run_detection"]:
            with utils.timer() as t:
                try:
                    dets = detection.run_detection(work, s["yolo_model"], s["conf"], s["imgsz"])
                except detection.DetectorUnavailable as exc:
                    res["warnings"].append(f"Detection skipped: {exc}")
            res["t_det"] = t["seconds"]
        mask, classes, seg_status = None, list(config.LANDCOVER_CLASSES), "off"
        if s["seg_mode"] != SEG_OFF:
            with utils.timer() as t:
                try:
                    if s["seg_mode"] == SEG_HEUR:
                        mask, seg_status = segmentation.heuristic_landcover(work), "heuristic"
                    else:
                        if s["seg_mode"] == SEG_DEMO:
                            model, meta = segmentation.build_demo_model()
                        elif s["ckpt"]:
                            model, meta = segmentation.load_unet(s["ckpt"])
                        else:
                            raise segmentation.SegmentationUnavailable("No checkpoint selected.")
                        classes, seg_status = meta["classes"], meta["status"]
                        mask = segmentation.predict_unet(model, work)
                except segmentation.SegmentationUnavailable as exc:
                    res["warnings"].append(f"Segmentation skipped: {exc}")
            res["t_seg"] = t["seconds"]
        records = [d.to_record(scale) for d in dets]
        seg_records = segmentation.mask_to_polygons(mask, classes, scale) if mask is not None else []
        pa = None
        layers: dict[str, dict] = {}
        if img.geo:
            try:
                pa = geospatial.pixel_area_m2(img.geo) / scale ** 2
                layers["Detections"] = geospatial.build_feature_collection(records, img.geo, "detections")
                layers["Land cover"] = geospatial.build_feature_collection(seg_records, img.geo, "land_cover")
            except geospatial.GeospatialError as exc:
                res["warnings"].append(f"Geospatial processing failed: {exc}")
        annotated = work
        if mask is not None:
            annotated = segmentation.overlay_mask(annotated, mask, classes, s["alpha"])
        annotated = detection.draw_detections(annotated, dets)
    res.update(seconds=total["seconds"], work=work, annotated=annotated, records=records, mask=mask,
               classes=classes, seg_status=seg_status, layers=layers, scale=scale,
               det_summary=metrics.detection_summary(records),
               area_table=metrics.class_area_table(mask, classes, pa) if mask is not None else None,
               stamp=datetime.now().strftime("%Y%m%d_%H%M%S"))
    save_outputs(img, res)
    return res


def image_space_json(img: ip.ImageData, res: dict) -> str:
    return json.dumps({"image": img.name, "height": img.size[0], "width": img.size[1],
                       "georeferenced": img.geo is not None, "coordinate_space": "original image pixels",
                       "detections": [{k: v for k, v in r.items() if k != "class_id"} for r in res["records"]]},
                      indent=2)


def save_outputs(img: ip.ImageData, res: dict) -> None:
    """Persist results to data/output (failures are non-fatal)."""
    try:
        out = config.OUTPUT_DIR / f"{img.name.rsplit('.', 1)[0]}_{res['stamp']}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "annotated.png").write_bytes(ip.encode_png(res["annotated"]))
        (out / "detections.csv").write_text(metrics.rows_to_csv(metrics.detection_dataframe(res["records"])))
        (out / "image_space.json").write_text(image_space_json(img, res))
        for name, fc in res["layers"].items():
            if fc["features"]:
                (out / f"{name.lower().replace(' ', '_')}.geojson").write_text(geospatial.feature_collection_to_json(fc))
        res["saved_to"] = str(out)
    except OSError as exc:
        res["warnings"].append(f"Could not save results to disk: {exc}")


def render_results(img: ip.ImageData, res: dict) -> None:
    for w in res["warnings"]:
        st.warning(w)
    n_veh = sum(1 for r in res["records"] if r["label"] in config.VEHICLE_LABELS)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Objects detected", len(res["records"]))
    c2.metric("Vehicles", n_veh)
    c3.metric("Processing time", metrics.format_duration(res["seconds"]))
    c4.metric("Georeferencing", "Yes" if img.geo else "No")
    tab_cmp, tab_stats, tab_map, tab_exp, tab_model = st.tabs(
        ["Comparison", "Statistics", "Map", "Export", "Model info"])
    with tab_cmp:
        a, b = st.columns(2)
        a.image(res["work"], caption="Original", use_container_width=True)
        b.image(res["annotated"], caption="Processed (segmentation overlay + detections)", use_container_width=True)
        if res["mask"] is not None:
            st.caption("Legend: " + " · ".join(f"{c}" for c in res["classes"][1:]))
    with tab_stats:
        l, r = st.columns(2)
        with l:
            st.subheader("Detections")
            if len(res["det_summary"]):
                show_table(res["det_summary"])
                fig = go.Figure()
                for row in res["det_summary"]:
                    fig.add_trace(go.Bar(name=row["label"], x=[row["label"]], y=[row["count"]],
                                         marker_color=utils.color_for(row["label"])))
                fig.update_layout(showlegend=False, xaxis_title="Object", yaxis_title="Count")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No objects detected at this confidence threshold (or detection is off).")
        with r:
            st.subheader("Land cover")
            if res["area_table"] is not None:
                tbl = res["area_table"]
                show_table(tbl)
                nz = [row for row in tbl if row["pixels"] > 0]
                if nz:
                    fig = go.Figure(go.Pie(labels=[row["class"] for row in nz],
                                           values=[row["pixels"] for row in nz],
                                           marker={"colors": [config.CLASS_COLORS.get(row["class"], "#888888")
                                                              for row in nz]}))
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Segmentation is off or unavailable.")
    with tab_map:
        if img.geo is None:
            st.info(geospatial.georeference_status(None))
        else:
            try:
                from streamlit_folium import st_folium
                fmap = map_visualizer.build_map(img.geo, ip.make_preview(res["work"], 1024), res["layers"])
                st_folium(fmap, height=620, use_container_width=True, returned_objects=[])
            except Exception as exc:  # noqa: BLE001
                st.error(f"Map could not be rendered: {exc}")
    with tab_exp:
        stem = img.name.rsplit(".", 1)[0]
        st.download_button("⬇ Annotated image (PNG)", ip.encode_png(res["annotated"]), f"{stem}_annotated.png", "image/png")
        st.download_button("⬇ Detections (CSV)", metrics.rows_to_csv(metrics.detection_dataframe(res["records"])),
                           f"{stem}_detections.csv", "text/csv")
        st.download_button("⬇ Detections in image space (JSON)", image_space_json(img, res), f"{stem}_image_space.json")
        if img.geo:
            for name, fc in res["layers"].items():
                if fc["features"]:
                    st.download_button(f"⬇ {name} (GeoJSON)", geospatial.feature_collection_to_json(fc),
                                       f"{stem}_{name.lower().replace(' ', '_')}.geojson", "application/geo+json")
                    try:
                        st.download_button(f"⬇ {name} (Shapefile ZIP)", geospatial.export_shapefile_zip(fc),
                                           f"{stem}_{name.lower().replace(' ', '_')}_shp.zip", "application/zip")
                    except geospatial.GeospatialError as exc:
                        st.caption(f"Shapefile export unavailable for {name}: {exc}")
        else:
            st.info("GeoJSON / Shapefile export requires georeferenced imagery. " + geospatial.georeference_status(None))
        if res.get("saved_to"):
            st.caption(f"Results also saved to: {res['saved_to']}")
    with tab_model:
        status = res["seg_status"]
        badge = {"trained": "b-ok", "heuristic": "b-warn", "demonstration": "b-bad", "unverified": "b-warn"}.get(status, "b-warn")
        st.markdown(f"Segmentation: <span class='badge {badge}'>{status}</span>", unsafe_allow_html=True)
        if status == "demonstration":
            st.error("Demonstration model = random weights. Its output is NOT meaningful.")
        elif status == "heuristic":
            st.info("Colour-rule heuristic: finds vegetation/water only; buildings and roads need a trained U-Net.")
        st.write(f"Detection model: `{res['settings']['yolo_model']}` · confidence ≥ {res['settings']['conf']}")
        st.write(f"Detection: {res.get('t_det', 0):.2f}s · Segmentation: {res.get('t_seg', 0):.2f}s · Scale: {res['scale']:.3f}")


def page_analysis(s: dict) -> None:
    st.markdown("<div class='hero'><h1>🛰️ AI Satellite Image Analyzer</h1>"
                "<p>Object detection, land-cover segmentation and geospatial export for satellite &amp; aerial imagery.</p></div>",
                unsafe_allow_html=True)
    img = get_image()
    if img is None:
        st.info("Upload a PNG, JPG or GeoTIFF, or use the synthetic sample, then run the analysis.")
        return
    for n in img.notes:
        st.warning(n)
    h, w = img.size
    m1, m2, m3 = st.columns(3)
    m1.metric("Size", f"{w} × {h}px")
    m2.metric("Format", img.source_format)
    m3.metric("Georeferencing", img.geo.crs if img.geo else "None")
    if img.geo is None:
        st.caption(geospatial.georeference_status(None))
    st.image(ip.make_preview(img.rgb), caption="Preview", use_container_width=True)
    key = (img.name, w, h)
    if st.button("▶ Run analysis", type="primary"):
        with st.spinner("Analysing image…"):
            try:
                st.session_state["result"] = (key, run_analysis(img, s))
            except Exception as exc:  # noqa: BLE001  – surface any unexpected failure to the user
                st.error(f"Analysis failed: {exc}")
    stored = st.session_state.get("result")
    if stored and stored[0] == key:
        render_results(img, stored[1])


def page_diagnostics() -> None:
    st.title("Dependency diagnostics")
    st.caption("Blocked or missing packages are reported here; the app does not bypass Windows security policies.")
    rows = utils.dependency_report()
    show_table(rows)
    st.write("**GeoTIFF support (rasterio):** " + ("enabled ✅" if geospatial.RASTERIO_AVAILABLE else "disabled ⚠️"))
    if not geospatial.RASTERIO_AVAILABLE:
        st.warning(geospatial.RASTERIO_ERROR)
    st.write("**Model files in models/:** " + (", ".join(p.name for p in config.MODELS_DIR.iterdir() if p.suffix in (".pt", ".pth", ".ckpt")) or "none yet"))


def page_about() -> None:
    st.title("About")
    st.markdown("""
- **Detection:** YOLOv8-OBB trained on DOTA (aerial) finds vehicles, ships, planes, tennis courts, etc. It does **not** detect buildings or roads.
- **Segmentation:** a colour-rule heuristic (vegetation, water) is available immediately. Buildings/roads require a U-Net trained with `train.py` on your labelled data.
- **Geospatial:** coordinates, GeoJSON, shapefiles and the map need a **georeferenced GeoTIFF** and a working rasterio. PNG/JPG are analysed in pixel space only – no coordinates are invented.
""")


def main() -> None:
    page, settings = sidebar()
    {"Analysis": lambda: page_analysis(settings), "Diagnostics": page_diagnostics, "About": page_about}[page]()


main()
