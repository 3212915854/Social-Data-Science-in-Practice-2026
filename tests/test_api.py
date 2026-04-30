"""Integration tests for the FINd FastAPI endpoint."""

import re

import numpy as np
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from PIL import Image

from api.main import app

CLIENT = TestClient(app)
HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _write_image(path, seed: int, shape=(96, 96, 3)) -> None:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=shape, dtype=np.uint8)
    Image.fromarray(pixels).save(path, format="JPEG")


def _post_compare(image1, image2):
    with image1.open("rb") as first, image2.open("rb") as second:
        return CLIENT.post(
            "/compare",
            files={
                "image1": (image1.name, first, "image/jpeg"),
                "image2": (image2.name, second, "image/jpeg"),
            },
        )


def _assert_response_shape(payload):
    assert set(payload) == {"image1_hash", "image2_hash", "distance"}
    assert HEX_RE.match(payload["image1_hash"])
    assert HEX_RE.match(payload["image2_hash"])
    assert isinstance(payload["distance"], int)


def test_compare_identical_images_returns_matching_hashes(tmp_path):
    """Same-image uploads must stay distance-zero for client dedupe checks."""
    image = tmp_path / "same.jpg"
    _write_image(image, seed=1)

    response = _post_compare(image, image)

    assert response.status_code == 200
    payload = response.json()
    _assert_response_shape(payload)
    assert payload["image1_hash"] == payload["image2_hash"]
    assert payload["distance"] == 0


def test_compare_different_images_returns_valid_distance(tmp_path):
    """Different synthetic uploads protect the upload-to-hash integration."""
    image1 = tmp_path / "a.jpg"
    image2 = tmp_path / "b.jpg"
    _write_image(image1, seed=1)
    _write_image(image2, seed=2)

    response = _post_compare(image1, image2)

    assert response.status_code == 200
    payload = response.json()
    _assert_response_shape(payload)
    assert 0 <= payload["distance"] <= 256


def test_compare_invalid_upload_returns_422(tmp_path):
    """Bad image bytes should be a client error, not an internal server error."""
    image = tmp_path / "valid.jpg"
    bad = tmp_path / "not-an-image.jpg"
    _write_image(image, seed=1)
    bad.write_bytes(b"not an image")

    response = _post_compare(image, bad)

    assert response.status_code == 422
    assert "could not be hashed" in response.json()["detail"]


def test_compare_unsupported_portrait_upload_returns_422(tmp_path):
    """Unsupported FINd shapes should be a documented client error path."""
    image = tmp_path / "landscape.jpg"
    portrait = tmp_path / "portrait.jpg"
    _write_image(image, seed=1)
    _write_image(portrait, seed=3, shape=(144, 96, 3))

    response = _post_compare(image, portrait)

    assert response.status_code == 422
    assert "could not be hashed" in response.json()["detail"]


def test_compare_decompression_bomb_returns_422(tmp_path, monkeypatch):
    """Oversized-image protection errors should stay client-visible."""
    image = tmp_path / "valid.jpg"
    _write_image(image, seed=1)

    def raise_bomb(_path):
        raise Image.DecompressionBombError("too many pixels")

    monkeypatch.setattr("api.main.hash_image", raise_bomb)

    response = _post_compare(image, image)

    assert response.status_code == 422
    assert "could not be hashed" in response.json()["detail"]


def test_openapi_schema_exposes_only_compare_path():
    """The generated docs should advertise only the required API operation."""
    paths = app.openapi()["paths"]
    assert paths.keys() == {"/compare"}
    assert paths["/compare"].keys() == {"post"}


def test_app_has_only_compare_api_route():
    """Route registration should stay scoped to the single required endpoint."""
    api_routes = [route for route in app.routes if isinstance(route, APIRoute)]
    assert [(route.path, route.methods) for route in api_routes] == [
        ("/compare", {"POST"})
    ]
