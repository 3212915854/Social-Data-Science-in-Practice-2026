# FINd Before/After Speedup

Same-workload CPU profile on Tier 1 (`data/meme_dev/`, 200 images).
Timing includes image open/decode and hash computation. Source files:
`bench/results/baseline_cpu_top20.txt` and
`bench/results/fast_cpu_top20.txt`.

| Measurement | baseline cumulative s | fast cumulative s | speedup |
|---|---:|---:|---:|
| Total profile | 35.351 | 1.645 | 21.49x |
| `box_filter` | 21.179 | 0.666 | 31.80x |
| luminance extraction | 13.310 | 0.188 | 70.80x |
| DCT | 0.353 | 0.385 | 0.92x |

The selected optimization targeted `box_filter`, the dominant baseline
hotspot. The DCT was intentionally not optimized and remains a small part
of total runtime.
