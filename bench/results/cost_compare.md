# Cost Comparison

Report-tier scaling uses `data/meme_images/` (2,070 images), seed 42, 10-image warmup, 5 timed repetitions, median plus IQR, and a timing scope that includes file I/O, image decode, and hash computation. Source files: `bench/results/fast_scaling.json` and `bench/results/imagehash_scaling.json`.

The reference baseline is not included in the report-tier scaling table because the release comparison is FINd-fast against pHash. Before/after baseline evidence is reported separately in `bench/results/speedup_table.md` using the same 200-image dev CPU profile workload.

| N | FINd fast median s | FINd fast IQR s | pHash median s | pHash IQR s | pHash speed advantage |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.074484 | 0.010278 | 0.005073 | 0.000115 | 14.68x |
| 50 | 0.368335 | 0.011705 | 0.025153 | 0.004052 | 14.64x |
| 200 | 1.466733 | 0.028543 | 0.098935 | 0.012850 | 14.83x |
| 1000 | 7.451613 | 0.185841 | 0.506179 | 0.077018 | 14.72x |
| 2070 | 17.445331 | 3.213410 | 1.050376 | 0.159755 | 16.61x |

| implementation | tier | N | peak MB |
|---|---|---:|---:|
| FINd fast | report | 2070 | 6.270428 |
| imagehash pHash | report | 2070 | 0.070795 |
