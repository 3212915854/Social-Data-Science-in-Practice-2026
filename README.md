# findb - Fast FINd perceptual hash

`findb` is a small Python package for computing FINd perceptual hashes.
It includes a faithful reference implementation, a NumPy-vectorized fast
implementation, a Hamming-distance helper, a FastAPI comparison endpoint,
benchmark scripts, and a Dockerfile.

## Installation

```bash
pip install -e .
```

For benchmark reproduction and tests with optional comparators:

```bash
pip install -e ".[dev]"
```

## Library Usage

```python
from findb import hash_image, hamming_hex

h1 = hash_image("image1.jpg")
h2 = hash_image("image2.jpg")
distance = hamming_hex(h1, h2)
```

`hash_image` uses the optimized FINd path. The faithful reference
implementation remains available in `findb.baseline`.

## Design Notes

The project keeps `findb.baseline` and `findb.fast` separate on purpose.
`findb.baseline` is the correctness oracle: it follows the supplied FINd
research implementation and is not tuned for speed. `findb.fast` changes only
the profiled bottlenecks, most importantly the box filter, and the tests check
that the optimized path remains bit-identical to the reference path.

This is why the fast implementation preserves a row-stride indexing quirk in
the original filter instead of replacing it with cleaner indexing. Matching the
hash contract is more important than making the reference algorithm look tidy.

## API

```bash
uvicorn api.main:app --port 8945
curl -X POST "http://127.0.0.1:8945/compare" \
    -F "image1=@a.jpg" \
    -F "image2=@b.jpg"
```

The response contains `image1_hash`, `image2_hash`, and `distance`.
Both hashes are 64-character hexadecimal FINd hashes, and `distance` is an
integer Hamming distance over the 256 hash bits. Invalid or unsupported image
uploads return HTTP 422.

## Docker

```bash
docker build -t findb -f docker/Dockerfile .
docker run -p 8945:8945 findb
```

The container exposes port `8945` and runs `uvicorn api.main:app`.

## Tests

```bash
python -m pytest
```

The public tests use synthetic images so they can run without the benchmark
dataset.

## Reproducing Benchmarks

The benchmark scripts are in `bench/`. The dataset is not included in this
repository. Place JPEGs under:

```text
data/meme_dev/
data/meme_images/
data/meme_full/
```

or set `FINDB_DATA_ROOT`, `FINDB_DEV_PATH`, `FINDB_REPORT_PATH`,
`FINDB_FULL_PATH`, or `MEME_DATA_PATH` before running. The report-tier
accuracy manifest in `bench/results/pair_manifest_v2.csv` expects the default
`data/meme_images/` layout.

See `bench/protocol.md` and `bench/accuracy_protocol.md` for methodology.
Canonical benchmark outputs are summarized in `bench/results/README.md`.

Typical reproduction commands are:

```bash
python -m bench.profile_cpu --impl baseline --tier dev --limit 200
python -m bench.profile_cpu --impl fast --tier dev --limit 200
python -m bench.profile_memory --impl baseline --tier dev --limit 10
python -m bench.profile_memory --impl fast --tier dev --limit 10
python -m bench.scaling --impl fast --tier report --warmup 10 --reps 5
python -m bench.scaling --impl imagehash --tier report --warmup 10 --reps 5
python -m bench.accuracy
python -m bench.length_ablation
python -m bench.robustness --sample-size 100
python -m bench.full_cost_confirmation --warmup 1 --reps 3
python scripts/generate_figures.py
```

## Evidence Map

- Library implementation: `findb/baseline.py`, `findb/fast.py`,
  `findb/distance.py`.
- REST API: `api/main.py`; Docker service: `docker/Dockerfile`.
- Correctness checks: `tests/test_fast_matches_baseline.py`,
  `tests/test_distance.py`, and `tests/test_api.py`.
- Benchmark methodology: `bench/protocol.md` and
  `bench/accuracy_protocol.md`.
- Canonical benchmark outputs: `bench/results/README.md`.
- Full written evaluation: `docs/final_report.pdf`.

## Report

See `docs/final_report.pdf` for the evaluation, optimization results,
comparison with `imagehash.phash`, and shipping recommendation.

## License

MIT. See `LICENSE`.
