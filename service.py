"""FastAPI interface for image search and catalogue thumbnails."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
import os

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from demo_data import prepare_demo
from retrieval import build_index, get_encoder, load_index, load_manifest, read_image

ROOT = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 8 * 1024 * 1024


@asynccontextmanager
async def lifespan(app):
    manifest_path = os.environ.get("FIELD_INDEX_MANIFEST")
    snapshot = os.environ.get("FIELD_INDEX_DIR")
    device = os.environ.get("FIELD_DEVICE", "cpu")
    encoder = os.environ.get("FIELD_ENCODER", "demo")
    if bool(manifest_path) != bool(snapshot):
        raise RuntimeError("Set both FIELD_INDEX_MANIFEST and FIELD_INDEX_DIR for a custom index.")
    if snapshot:
        catalogue = load_index(Path(snapshot), Path(manifest_path), device)
        samples = catalogue.cards[:6]
    else:
        path = Path(os.environ.get("FIELD_DEMO_DIR", ROOT / ".fielddemo"))
        manifest, queries = prepare_demo(path)
        catalogue = build_index(load_manifest(manifest), get_encoder(encoder, device))
        samples = load_manifest(queries)
    app.state.catalogue = catalogue
    app.state.samples = samples
    app.state.images = {card.id: card for card in [*catalogue.cards, *samples]}
    app.state.is_demo = not bool(snapshot)
    try:
        yield
    finally:
        catalogue.close()


app = FastAPI(title="Field Index", description="FAISS visual search for collectible images.", lifespan=lifespan)
app.mount("/ui", StaticFiles(directory=ROOT / "ui"), name="ui")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "ui" / "index.html")


@app.get("/api/catalogue")
def catalogue_info(request: Request):
    state = request.app.state
    return {"count": len(state.catalogue.cards), "encoder": state.catalogue.encoder.name,
            "index": "FAISS HNSW", "demo_catalogue": state.is_demo,
            "samples": [card.public() for card in state.samples]}


@app.get("/api/image/{card_id}")
def get_image(card_id: str, request: Request):
    card = request.app.state.images.get(card_id)
    if card is None:
        raise HTTPException(404, "Card image was not found.")
    return FileResponse(card.image, headers={"X-Content-Type-Options": "nosniff"})


@app.post("/api/search")
async def search(
    request: Request,
    k: Annotated[int, Form(ge=1, le=50)] = 6,
    sample_id: Annotated[str | None, Form()] = None,
    image: Annotated[UploadFile | None, File()] = None,
):
    state = request.app.state
    if bool(sample_id) == (image is not None):
        raise HTTPException(422, "Provide one sample ID or one image upload.")
    if image is not None:
        try:
            data = await image.read(MAX_UPLOAD_BYTES + 1)
        finally:
            await image.close()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Choose an image under 8 MB.")
        source = data
    else:
        card = state.images.get(sample_id)
        if card is None:
            raise HTTPException(404, "Sample card was not found.")
        source = card.image
    try:
        query = await run_in_threadpool(read_image, source)
        matches, timings = await run_in_threadpool(state.catalogue.search, query, k, exclude=sample_id)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    return {
        "matches": [{"rank": rank, **match.public(), "similarity": round(score, 5)}
                    for rank, (match, score) in enumerate(matches, 1)],
        **{name: round(value, 3) for name, value in timings.items()},
        "encoder": state.catalogue.encoder.name,
    }
