# Full-Tier Cost Confirmation

- Tier: full (`data/meme_full/`, 55,972 images).
- Warm-up images: 1.
- Timed repetitions: 3.
- Scope: runtime only, including file I/O, image decode, and hash computation.
- Memory note: full-tier `tracemalloc` was skipped after the standard `bench/scaling.py` path exceeded 35 minutes without writing a FINd-fast artifact; memory evidence remains the dev/report-tier evidence already reported elsewhere.

| N | FINd fast median s | pHash median s | pHash speed advantage |
|---:|---:|---:|---:|
| 10 | 0.076146 | 0.005656 | 13.46x |
| 50 | 0.385619 | 0.026162 | 14.74x |
| 200 | 1.514986 | 0.119415 | 12.69x |
| 1000 | 7.918559 | 0.549933 | 14.40x |
| 2070 | 16.260997 | 1.089490 | 14.93x |
| 55972 | 497.145493 | 38.481313 | 12.92x |

- Report-tier ratio at N=2,070: 16.61x.
- Full-tier ratio at N=55,972: 12.92x.
- +/-20% report-tier band: [13.29x, 19.93x].
- Verdict: outside the +/-20% band.

This is a scaling confirmation, not a replacement for full memory profiling.
