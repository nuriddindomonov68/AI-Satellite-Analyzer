import numpy as np
import pytest

from src import metrics as m
from src import segmentation as seg
import config

RECS = [
    {"label": "small vehicle", "confidence": 0.9, "bbox_px": [0, 0, 5, 5]},
    {"label": "small vehicle", "confidence": 0.5, "bbox_px": [1, 1, 6, 6]},
    {"label": "plane", "confidence": 0.8, "bbox_px": [2, 2, 9, 9]},
]


def test_detection_summary():
    s = m.detection_summary(RECS).set_index("label")
    assert s.loc["small vehicle", "count"] == 2
    assert s.loc["small vehicle", "mean_confidence"] == pytest.approx(0.7)
    assert s.loc["plane", "max_confidence"] == 0.8


def test_detection_summary_empty():
    assert m.detection_summary([]).empty and list(m.detection_dataframe([]).columns)[0] == "label"


def test_confusion_matrix_and_scores():
    target = np.array([[0, 0, 1, 1], [1, 1, 2, 2]])
    pred = np.array([[0, 1, 1, 1], [1, 1, 2, 0]])
    cm = m.confusion_matrix(pred, target, 3)
    assert cm.tolist() == [[1, 1, 0], [0, 4, 0], [1, 0, 1]]
    assert m.pixel_accuracy(pred, target) == pytest.approx(6 / 8)
    iou = m.iou_per_class(cm)
    assert iou[1] == pytest.approx(4 / 5) and iou[0] == pytest.approx(1 / 3)
    assert m.mean_iou(cm) == pytest.approx(np.mean([1 / 3, 4 / 5, 1 / 2]))
    assert m.dice_per_class(cm)[1] == pytest.approx(8 / 9)


def test_perfect_prediction():
    t = np.random.default_rng(0).integers(0, 4, (32, 32))
    cm = m.confusion_matrix(t, t, 4)
    assert m.pixel_accuracy(t, t) == 1.0 and m.mean_iou(cm) == pytest.approx(1.0)


def test_absent_class_gives_nan():
    cm = m.confusion_matrix(np.zeros((4, 4), int), np.zeros((4, 4), int), 3)
    assert np.isnan(m.iou_per_class(cm)[2])


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        m.pixel_accuracy(np.zeros((2, 2)), np.zeros((3, 3)))


def test_class_area_table():
    mask = np.array([[0, 0, 3, 3], [3, 3, 4, 4]], np.uint8)
    t = m.class_area_table(mask, config.LANDCOVER_CLASSES, pixel_area_m2=2.0).set_index("class")
    assert t.loc["vegetation", "pixels"] == 4 and t.loc["vegetation", "percent"] == pytest.approx(50)
    assert t.loc["water", "area_m2"] == 4.0 and t["percent"].sum() == pytest.approx(100)


def test_format_duration():
    assert m.format_duration(0.25) == "250 ms" and m.format_duration(2.5) == "2.50 s"


def test_heuristic_landcover_separates_green_and_blue():
    img = np.zeros((40, 80, 3), np.uint8)
    img[:, :40] = (40, 160, 40)     # grass
    img[:, 40:] = (30, 60, 170)     # water
    mask = seg.heuristic_landcover(img)
    assert (mask[:, :35] == config.LANDCOVER_CLASSES.index("vegetation")).all()
    assert (mask[:, 45:] == config.LANDCOVER_CLASSES.index("water")).all()


def test_mask_to_polygons_scale_and_filter():
    mask = np.zeros((100, 100), np.uint8)
    mask[10:50, 10:60] = 4           # 40 x 50 water block
    mask[80:82, 80:82] = 4           # tiny speck, filtered
    recs = seg.mask_to_polygons(mask, config.LANDCOVER_CLASSES, scale=0.5)
    assert len(recs) == 1 and recs[0]["label"] == "water"
    xs = [p[0] for p in recs[0]["polygon_px"]]
    assert max(xs) == pytest.approx(118, abs=2)          # 59 / 0.5
    assert recs[0]["area_px"] == pytest.approx(39 * 49 / 0.25, rel=0.05)


def test_overlay_keeps_class_zero_untouched():
    img = np.full((10, 10, 3), 100, np.uint8)
    mask = np.zeros((10, 10), np.uint8)
    mask[:, 5:] = 4
    out = seg.overlay_mask(img, mask, config.LANDCOVER_CLASSES)
    assert (out[:, :5] == 100).all() and not (out[:, 5:] == 100).all()
