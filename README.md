# Field Index

Find visually similar collectible cards with a FastAPI service, Hugging Face ViT embeddings and a FAISS HNSW index. The browser interface supports image upload, ranked results and side-by-side comparison for catalogue review.

![Field Index showing ranked card matches from a ViT Tiny embedding and FAISS HNSW](docs/catalogue-search.jpg)

![Side-by-side comparison of a query card and its closest catalogue match](docs/catalogue-comparison.jpg)

## Run locally

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
uvicorn service:app --host 127.0.0.1 --port 8000
```

Open [Field Index](http://127.0.0.1:8000/). The default demo descriptor works without downloading model weights. To run the ViT Tiny workflow shown in the screenshots, install the additional dependencies and restart with the encoder selected.

```sh
python -m pip install -r requirements-vit.txt
FIELD_ENCODER=WinKawaks/vit-tiny-patch16-224 uvicorn service:app --host 127.0.0.1 --port 8000
```

The ViT worker runs in a separate process so FAISS and PyTorch can use their native OpenMP runtimes independently. Both indexing and queries use the same encoder and unit-length vectors. The returned score is cosine similarity.

## Index a catalogue

The manifest has the columns `id,title,group,collection,variant,image`. Use unique IDs and image paths relative to the manifest folder. A `group` identifies the same catalogue item across legitimately related scans. Choose the encoder with `--encoder` and set the number of images encoded at once with `--batch`.

```sh
python searchctl.py demo
python searchctl.py build .fielddemo/catalogue.csv data/aviary-index --batch 32
FIELD_INDEX_MANIFEST=.fielddemo/catalogue.csv FIELD_INDEX_DIR=data/aviary-index uvicorn service:app
```

Snapshots contain a FAISS index and metadata tied to the manifest digest and encoder. Build a new snapshot after changing the catalogue. `POST /api/search` accepts a multipart `image` or `sample_id` and an optional `k`. See [OpenAPI docs](http://127.0.0.1:8000/docs) while the server is running.

```sh
curl -F 'image=@scan.jpg' -F 'k=10' http://127.0.0.1:8000/api/search
```

## Benchmark

```sh
python searchctl.py benchmark --k 3
python searchctl.py benchmark --catalogue catalogue.csv --queries held-out.csv --k 10
```

Measured on an Apple Silicon CPU with 18 indexed demo scans, six held-out query scans, and three relevant scans per query. Queries and indexed scans are different renderings of the same six artworks.

| Encoder | Precision@3 | Recall@3 | Query p95 | FAISS p95 |
| --- | ---: | ---: | ---: | ---: |
| Demo descriptor | 1.00 | 1.00 | 0.80 ms | 0.015 ms |
| ViT Tiny | 1.00 | 1.00 | 10.90 ms | 0.021 ms |
| ViT Small | 1.00 | 1.00 | 20.66 ms | 0.034 ms |

Query time covers encoding and index search after one warm-up request. It excludes HTTP transfer and image decoding. Precision divides the number of relevant hits by the requested `k`. Recall divides by all catalogue members of the query group. The portfolio's 100,000-image benchmark requires its original catalogue, query labels and machine profile.

## Run in Docker

```sh
docker build -t field-index .
docker run --rm -p 127.0.0.1:8000:8000 field-index
```

The ViT image uses CPU-only PyTorch. The first start downloads the selected model weights.

```sh
docker build --build-arg REQUIREMENTS=requirements-vit.txt -t field-index:vit .
docker run --rm -p 127.0.0.1:8000:8000 \
  -e FIELD_ENCODER=WinKawaks/vit-tiny-patch16-224 field-index:vit
```

Open [Field Index](http://127.0.0.1:8000/) or query the running container with a bundled sample.

```sh
curl -f -F 'sample_id=AV01-Q' -F 'k=3' http://127.0.0.1:8000/api/search
```

Builds can use a reachable wheel mirror with `--build-arg PIP_FIND_LINKS=URL`. Set `--build-arg PIP_NO_INDEX=1` for builds that use only mirrored wheels. The ViT mirror needs the CPU PyTorch wheel for the target Linux architecture.

## Tests

```sh
python -m pip install pytest httpx
python -m pytest -q
```

The sample artwork and sources are documented in [demo credits](demo/ATTRIBUTION.md).
