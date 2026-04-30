# Robustness Study

- Sample: 100 dev-tier images.
- Seed: 42.
- Comparator: `imagehash.phash`, matching the existing accuracy and cost comparison protocol.
- Perturbations: JPEG quality 50, 80% resize, 5 degree rotation, and 120% brightness.
- Metric: original-vs-perturbed normalized Hamming distance; lower is more stable.

| Perturbation | FINd fast median | imagehash pHash median |
|---|---:|---:|
| jpeg_q50 | 0.007812 | 0.000000 |
| resize_80 | 0.031250 | 0.000000 |
| rotate_5 | 0.281250 | 0.156250 |
| brightness_120 | 0.039062 | 0.031250 |

## Conclusion

Both algorithms stay most stable under JPEG compression and brightness gain (JPEG medians: FINd 0.007812, pHash 0.000000), but the 5 degree rotation is the clear robustness limit (rotation medians: FINd 0.281250, pHash 0.156250). Small geometric changes therefore need threshold slack or a rotation-aware preprocessing path before being treated as near-duplicates.
