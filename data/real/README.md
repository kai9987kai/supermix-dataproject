# Real-data snapshots

Two sources from the UCI Machine Learning Repository, both under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These terms apply to this directory's dataset records, not the synthetic fixtures elsewhere in the repo.

| Snapshot | Attribution | Input and target |
| --- | --- | --- |
| optdigits | E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository | Inline 8 × 8 grayscale digit array, values 0–16; digit label |
| wine-quality | P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis (2009), [Wine Quality](https://doi.org/10.24432/C56S3T), UCI Machine Learning Repository | Red or white plus 11 physicochemical measurements; ordinal sensory score |

Adaptations: converted source files to JSONL; grouped identical model inputs; kept one representative from same-label duplicates and excluded groups with inconsistent labels. No augmentation or value rescaling. Each row gives the source member, original line number and dataset DOI. The manifest pins archive SHA-256s, records source and dropped-row counts, and provides a SHA-256 for every shard.

**Digits:** Rows in test come only from the original publisher test source, which used writers separate from the publisher's training source. Validation is a deterministic 15% hash bucket within the original training source and is **not** writer-disjoint from training. De-duplication reduces the original test set, so this is not the official benchmark unchanged. Scale values by 16 if a loader expects [0,1].

**Wine:** Deterministic 70/15/15 hash buckets, not an official test split. The buckets are grouped by exact typed measurement vector, not by vineyard or production batch, and they are not stratified. Check target imbalance and report per class or with mean absolute error. These data describe a particular sample collection, not quality or health advice.

```sh
python realdata.py verify
python realdata.py import
```

Verification is offline. Import re-fetches only the two pinned source archives (or uses `--archives-dir` with the exact originals), and refuses changed archive digests. Keep these snapshots separately attributed if exporting them, and do not merge any test rows into training.
