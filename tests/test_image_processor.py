import cv2
import numpy as np
import pytest

import config
from src import image_processor as ip


def png_bytes(arr, ext=".png"):
    ok, buf = cv2.imencode(ext, arr)
    assert ok
    return buf.tobytes()


def test_load_png_rgb():
    arr = np.random.default_rng(0).integers(0, 255, (64, 80, 3), dtype=np.uint8)
    img = ip.load_image("a.png", png_bytes(arr))
    assert img.rgb.shape == (64, 80, 3) and img.rgb.dtype == np.uint8
    assert img.geo is None and img.source_format == "PNG"


def test_load_jpg():
    arr = np.full((64, 64, 3), 120, np.uint8)
    img = ip.load_image("a.JPG", png_bytes(arr, ".jpg"))
    assert img.rgb.shape == (64, 64, 3)


def test_grayscale_and_rgba_become_rgb():
    gray = np.full((50, 50), 77, np.uint8)
    assert ip.load_image("g.png", png_bytes(gray)).rgb.shape == (50, 50, 3)
    rgba = np.full((50, 50, 4), 200, np.uint8)
    assert ip.load_image("r.png", png_bytes(rgba)).rgb.shape == (50, 50, 3)


def test_ensure_rgb_multiband_and_two_band():
    assert ip.ensure_rgb(np.zeros((4, 4, 8), np.uint8)).shape == (4, 4, 3)
    assert ip.ensure_rgb(np.zeros((4, 4, 2), np.uint8)).shape == (4, 4, 3)


def test_uint16_is_stretched_to_uint8():
    arr = np.tile(np.linspace(0, 60000, 64, dtype=np.uint16), (64, 1))[..., None].repeat(3, 2)
    out = ip.to_uint8(arr)
    assert out.dtype == np.uint8 and out.max() == 255 and out.min() == 0


@pytest.mark.parametrize("name,data", [("a.gif", b"x"), ("a", b"x"), ("a.png", b"")])
def test_validate_rejects_bad_uploads(name, data):
    with pytest.raises(ip.ImageValidationError):
        ip.validate_upload(name, data)


def test_corrupt_bytes_rejected():
    with pytest.raises(ip.ImageValidationError):
        ip.load_image("a.png", b"not an image at all")


def test_too_small_rejected():
    with pytest.raises(ip.ImageValidationError):
        ip.load_image("a.png", png_bytes(np.zeros((8, 8, 3), np.uint8)))


def test_resize_keeps_aspect_and_never_upscales():
    img = np.zeros((400, 800, 3), np.uint8)
    out, scale = ip.resize_image(img, 200)
    assert out.shape[:2] == (100, 200) and scale == pytest.approx(0.25)
    same, s1 = ip.resize_image(img, 5000)
    assert same.shape == img.shape and s1 == 1.0
    with pytest.raises(ValueError):
        ip.resize_image(img, 0)


def test_normalize_range_and_standardisation():
    img = np.array([[[0, 128, 255]]], np.uint8)
    n = ip.normalize_image(img)
    assert n.dtype == np.float32 and n.min() == 0.0 and n.max() == 1.0
    z = ip.normalize_image(img, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    assert z[0, 0, 0] == pytest.approx(-1.0) and z[0, 0, 2] == pytest.approx(1.0)


def test_preview_and_encode_roundtrip():
    img = ip.create_sample_image(256)
    assert max(ip.make_preview(img, 128).shape[:2]) == 128
    decoded = ip.decode_image_bytes(ip.encode_png(img))
    assert np.array_equal(decoded, img)


def test_sample_image_is_valid_and_deterministic():
    a, b = ip.create_sample_image(), ip.create_sample_image()
    assert a.shape == (768, 768, 3) and np.array_equal(a, b)


def test_tiff_without_rasterio_falls_back(monkeypatch):
    from src import geospatial
    monkeypatch.setattr(geospatial, "RASTERIO_AVAILABLE", False)
    monkeypatch.setattr(geospatial, "RASTERIO_ERROR", "blocked")
    data = png_bytes(np.full((64, 64, 3), 90, np.uint8), ".tiff")
    img = ip.load_image("x.tif", data)
    assert img.geo is None and any("Rasterio is unavailable" in n for n in img.notes)
