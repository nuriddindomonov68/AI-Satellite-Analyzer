"""Detection logic that needs neither ultralytics nor internet."""
import numpy as np
import pytest

from src import detection as d


def test_unknown_model_is_never_downloaded():
    with pytest.raises(d.DetectorUnavailable, match="allow-list"):
        d.resolve_weights("https://evil.example/model.pt")


def test_local_weights_path_is_used(tmp_path):
    f = tmp_path / "my.pt"
    f.write_bytes(b"x")
    assert d.resolve_weights(str(f)) == f


def test_detection_record_scaling_and_drawing():
    det = d.Detection("small vehicle", 9, 0.87, ((10, 10), (30, 10), (30, 20), (10, 20)))
    rec = det.to_record(scale=0.5)
    assert rec["bbox_px"] == [20.0, 20.0, 60.0, 40.0] and rec["confidence"] == 0.87
    img = np.zeros((64, 64, 3), np.uint8)
    out = d.draw_detections(img, [det])
    assert out.shape == img.shape and out.any() and not img.any()
    assert d.filter_by_confidence([det], 0.9) == []
