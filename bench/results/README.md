# Benchmark Results

This folder keeps the canonical benchmark artifacts used by the report. It
does not include the image dataset. Paths inside manifests assume the default
public layout `data/meme_*`.

## Canonical Artifacts

| Artifact | Supports |
|---|---|
| `speedup_table.md` | Before/after FINd baseline vs FINd-fast CPU profile speedup on the dev tier. |
| `baseline_cpu_top20.txt` | Baseline CPU bottleneck evidence. |
| `fast_cpu_top20.txt` | Optimized CPU profile evidence. |
| `memory_compare.md` | Dev-tier baseline vs fast memory smoke comparison. |
| `cost_compare.md` | Report-tier FINd-fast vs pHash runtime and memory comparison. |
| `fast_scaling.json` | Source runtime/memory artifact for FINd-fast in `cost_compare.md`. |
| `imagehash_scaling.json` | Source runtime/memory artifact for pHash in `cost_compare.md`. |
| `pair_manifest_v2.csv` | Replacement-free report-tier accuracy pair manifest. |
| `accuracy_v2/` | Canonical FINd-fast vs pHash accuracy result and ROC plot. |
| `length_ablation/` | FINd hash-length sensitivity artifacts. |
| `robustness/` | Bounded perturbation robustness artifacts. |
| `full_cost_confirmation_r3/` | Repeated full-tier runtime-only confirmation. |
| `figures/` | Figures used in the report. |

Superseded, smoke, and historical process artifacts were intentionally left
out of the public release folder.
