"""Encoders, manifests, and persisted cosine-similarity indexes."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Protocol
import csv
import json
import re
import tempfile

from encoder import ViTEncoder
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
MAX_PIXELS = 25_000_000
IMAGE_FORMATS = {"PNG", "JPEG", "WEBP"}
HNSW_NEIGHBOURS = 32


@dataclass(frozen=True)
class Card:
    id: str
    title: str
    group: str
    collection: str
    variant: str
    image: Path

    def public(self):
        return {"id": self.id, "title": self.title, "collection": self.collection,
                "variant": self.variant, "image_url": f"/api/image/{self.id}"}


def read_image(source: Path | bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(source) if isinstance(source, bytes) else source) as image:
            if image.format not in IMAGE_FORMATS:
                raise ValueError("Choose a PNG, JPEG or WebP card image.")
            if image.width * image.height > MAX_PIXELS or min(image.size) < 32:
                raise ValueError("Use an image at least 32 px across and under 25 megapixels.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Could not read that image as PNG, JPEG or WebP.") from exc


def load_manifest(manifest: Path) -> list[Card]:
    root = manifest.resolve().parent
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = ("id", "title", "group", "collection", "variant", "image")
        if not set(fields).issubset(reader.fieldnames or ()):
            raise ValueError(f"{manifest} must contain {', '.join(fields)}.")
        cards = []
        ids = set()
        for line, row in enumerate(reader, 2):
            values = [(row.get(name) or "").strip() for name in fields]
            key = values[0]
            if not ID.fullmatch(key) or key in ids or not all(values):
                raise ValueError(f"Invalid or duplicate record on {manifest}:{line}.")
            image = (root / values[-1]).resolve()
            if not image.is_relative_to(root) or not image.is_file():
                raise ValueError(f"Image must exist inside the manifest directory on line {line}.")
            ids.add(key)
            cards.append(Card(*values[:-1], image))
    if not cards:
        raise ValueError(f"{manifest} has no card rows.")
    return cards


class Encoder(Protocol):
    name: str

    def encode(self, images: list[Image.Image]) -> np.ndarray: ...


class DemoEncoder:
    name = "demo"

    def encode(self, images):
        features = []
        for image in images:
            width, height = image.size
            art = image.crop((width * .11, height * .12, width * .89, height * .77))
            rgb = np.asarray(art.resize((24, 24), Image.Resampling.LANCZOS), np.float32) / 255
            light = rgb.mean(axis=2)
            gradients = np.concatenate((np.diff(light, axis=0).ravel(), np.diff(light, axis=1).ravel()))
            centred = (rgb - rgb.mean(axis=(0, 1))).ravel()
            histograms = [np.histogram(rgb[:, :, channel], bins=12, range=(0, 1), density=True)[0]
                          for channel in range(3)]
            features.append(np.concatenate((centred, 3 * gradients, .55 * np.concatenate(histograms))))
        return np.asarray(features, dtype=np.float32)


def get_encoder(name: str, device="cpu") -> Encoder:
    return DemoEncoder() if name == DemoEncoder.name else ViTEncoder(name, device)


def normalise(vectors):
    import faiss

    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0):
        raise ValueError("Every embedding needs a finite nonzero vector.")
    faiss.normalize_L2(vectors)
    return vectors


class Catalogue:
    def __init__(self, index, cards: list[Card], encoder: Encoder):
        self.index = index
        self.cards = cards
        self.encoder = encoder
        self.lock = Lock()
        if index.ntotal != len(cards):
            raise ValueError("Index and card manifest disagree.")

    def close(self):
        if isinstance(self.encoder, ViTEncoder):
            self.encoder.close()

    def search(self, image: Image.Image, limit=6, *, exclude=None):
        import faiss

        if limit < 1:
            raise ValueError("Result count must be positive.")
        start = perf_counter()
        with self.lock:
            query = normalise(self.encoder.encode([image]))
        encoded = perf_counter()
        if query.shape[1] != self.index.d:
            raise ValueError("Query encoder dimension differs from the built index.")
        faiss.omp_set_num_threads(1)
        n = min(limit + int(exclude is not None), len(self.cards))
        scores, rows = self.index.search(query, n)
        end = perf_counter()
        matches = [(self.cards[row], float(np.clip(score, -1, 1)))
                   for row, score in zip(rows[0], scores[0])
                   if row >= 0 and self.cards[row].id != exclude]
        return matches[:limit], {"embedding_ms": (encoded - start) * 1000,
                                "index_ms": (end - encoded) * 1000,
                                "query_ms": (end - start) * 1000}


def build_index(cards: list[Card], encoder: Encoder, batch=32) -> Catalogue:
    import faiss

    if not cards or batch < 1:
        raise ValueError("An index needs at least one card and a positive batch size.")
    index = None
    faiss.omp_set_num_threads(min(4, faiss.omp_get_max_threads()))
    for start in range(0, len(cards), batch):
        images = [read_image(card.image) for card in cards[start:start + batch]]
        vectors = normalise(encoder.encode(images))
        if index is None:
            index = faiss.IndexHNSWFlat(vectors.shape[1], HNSW_NEIGHBOURS, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = 96
            index.hnsw.efSearch = 72
        index.add(vectors)
    return Catalogue(index, cards, encoder)


def save_index(path: Path, catalogue: Catalogue, manifest: Path):
    import faiss

    if path.exists():
        raise ValueError("Choose a new index directory.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".field-index-") as temp:
        staged = Path(temp) / "snapshot"
        staged.mkdir()
        faiss.write_index(catalogue.index, str(staged / "cards.faiss"))
        metadata = {"format": 1, "encoder": catalogue.encoder.name, "dimension": catalogue.index.d,
                    "count": len(catalogue.cards), "manifest_sha256": sha256(manifest.read_bytes()).hexdigest()}
        (staged / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        staged.rename(path)


def load_index(path: Path, manifest: Path, device="cpu") -> Catalogue:
    import faiss

    metadata = json.loads((path / "metadata.json").read_text())
    if metadata["format"] != 1 or metadata["manifest_sha256"] != sha256(manifest.read_bytes()).hexdigest():
        raise ValueError("This snapshot does not match the current manifest. Build a fresh index.")
    cards = load_manifest(manifest)
    index = faiss.read_index(str(path / "cards.faiss"))
    if metadata["dimension"] != index.d or metadata["count"] != index.ntotal:
        raise ValueError("The snapshot is incomplete or inconsistent.")
    return Catalogue(index, cards, get_encoder(metadata["encoder"], device))


def evaluate(catalogue: Catalogue, queries: list[Card], k: int):
    from collections import Counter

    ids = {card.id for card in catalogue.cards}
    paths = {card.image for card in catalogue.cards}
    counts = Counter(card.group for card in catalogue.cards)
    if k < 1 or not queries:
        raise ValueError("Specify a positive k and at least one labelled query.")
    metrics = []
    for query in queries:
        if query.id in ids or query.image in paths or not counts[query.group]:
            raise ValueError(f"Query {query.id} needs a distinct image and a labelled group in the index.")
        matches, timings = catalogue.search(read_image(query.image), k)
        relevant = sum(card.group == query.group for card, _ in matches)
        metrics.append((relevant / k, relevant / counts[query.group],
                        timings["query_ms"], timings["index_ms"]))
    precision, recall, latency, index_latency = np.array(metrics).T
    return {"encoder": catalogue.encoder.name, "catalogue_size": len(catalogue.cards), "queries": len(queries),
            "k": k, "precision_at_k": round(float(precision.mean()), 4),
            "recall_at_k": round(float(recall.mean()), 4),
            "query_p50_ms": round(float(np.percentile(latency, 50)), 3),
            "query_p95_ms": round(float(np.percentile(latency, 95)), 3),
            "index_p95_ms": round(float(np.percentile(index_latency, 95)), 3)}
