"""FastAPI entry point for FINd image comparison.

Assumptions: `findb.fast.hash_image` accepts filesystem paths, so uploads are
written to short-lived temporary files before hashing.
"""

from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

from findb.distance import hamming_hex
from findb.fast import hash_image

app = FastAPI(title="FINd API")


async def _hash_upload(upload: UploadFile) -> str:
    """Hash one uploaded image through a short-lived filesystem path.

    Invalid images, or images outside the reference FINd implementation's
    supported shape envelope, are reported as client errors by the endpoint
    instead of leaking an internal traceback.
    """
    suffix = Path(upload.filename or "").suffix
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(await upload.read())
            # Pillow opens by path in the library layer, so the file is closed
            # before ``hash_image`` receives the temporary filename. This also
            # keeps the endpoint portable to platforms that lock open tempfiles.
            tmp.flush()
            tmp_path = Path(tmp.name)
        return hash_image(str(tmp_path))
    except (OSError, ValueError, IndexError, Image.DecompressionBombError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"image could not be hashed by FINd: {upload.filename}",
        ) from exc
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


@app.post("/compare")
async def compare_images(
    image1: UploadFile = File(...),
    image2: UploadFile = File(...),
):
    """Return two 64-character FINd hashes and their integer Hamming distance."""
    image1_hash = await _hash_upload(image1)
    image2_hash = await _hash_upload(image2)
    return {
        "image1_hash": image1_hash,
        "image2_hash": image2_hash,
        "distance": hamming_hex(image1_hash, image2_hash),
    }
