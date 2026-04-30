# Accuracy Protocol

The comparison algorithm is `imagehash.phash`. It is a conventional
perceptual-hashing baseline among the allowed `imagehash` algorithms and is
available as a stable Python function.

## Image Set

- Tier: report only.
- Default path: `data/meme_images/`.
- Expected count: 2,070 JPEGs.
- Expected family prefixes: 1,035.
- Filename contract: `XXXX_YYYYYYYY.jpg`.

Ground truth is derived only from filenames:

- same four-digit prefix: positive pair
- different four-digit prefix: negative pair

No manual labels, synthetic transforms, or cross-tier pairs are used in the
main accuracy result.

## Pair Sampling

The canonical public manifest is `bench/results/pair_manifest_v2.csv`.
It contains 2,070 pairs: 1,035 positive and 1,035 negative, sampled without
replacement where possible and fixed with seed 42. The older 5,000-pair
with-replacement sensitivity run is intentionally not included in this public
release folder to avoid confusing it with the headline result.

## Hashes And Distances

- FINd implementation: optimized FINd, `findb.fast.hash_image`.
- FINd hash length: 256 bits.
- Comparator: `imagehash.phash` with library defaults.
- pHash hash length: read from the returned `imagehash.ImageHash` object.
- Distance: Hamming distance between hash bits.
- Normalized distance: Hamming distance divided by bit length.

## Threshold Sweep

FINd thresholds are all raw Hamming thresholds from 0 through 256. pHash
thresholds are all raw Hamming thresholds from 0 through the runtime bit
length. ROC plots use normalized distance so algorithms with different hash
lengths can be compared on the same axis.

At every threshold, compute:

- true positives
- false positives
- true negatives
- false negatives
- precision
- recall
- F1
- true positive rate
- false positive rate

The reported threshold is the F1-best threshold. If thresholds tie on F1,
the smallest threshold is chosen.

Canonical outputs are in `bench/results/accuracy_v2/`.
