# Real audio and handwriting agreement

This derived collection asks whether a real spoken digit and a real handwritten digit are the same number. It references the existing [speech feature snapshot](../speech) and [handwritten-digit snapshot](../real). The reference records are **not** new recordings or pictures.

- **4,000 train, 1,000 validation, 1,000 test**, half matches.
- Each block combines a complete ten-digit voice set with one image per digit. A derangement assigns the mismatches. Each voice and selected image appears once with each label per block.
- Source integrity is pinned by SHA-256. Each pair has both inputs in the same original split; no audio speaker or handwriting sample is reassigned.
- Audio comes from [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset), CC BY-SA 4.0. Image matrices come from E. Alpaydin and C. Kaynak's [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI, CC BY 4.0. The paired manifest is licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); constituent licences and attribution remain intact.

Open the shards using `gzip.open(..., "rt", encoding="utf-8")`. Use `paired_digits.load_sources(root, split)` to index the two referenced shards, then `model_input(row, audio, images)` to pass only model-facing content. **Do not feed IDs, source references, filenames, targets, or group order to the model.** The source identifiers can reveal digits and are only for resolving assets.

Under independent per-row inference with metadata withheld, a fixed prediction based on either exact input alone has 50% accuracy because that input occurs equally often under each label. The main baseline classifies each input separately using centroids fitted on training data, then compares the predicted digits. It scores 68.7% on validation and 83.4% on test, compared to 50% for both single-input controls. Requiring both the positive and negative row for a given audio clip to be correct gives 43.2% on validation and 69.2% on test. These are **not** SUPERMIX results. Each evaluation split still has just one speech speaker.

```sh
python paired_digits.py verify
python paired_digits.py baseline
```

Use `python paired_digits.py build` to regenerate the pairs from the checked-out snapshots. No downloads are needed. The published [baseline](baseline.json) and [manifest](manifest.json) record the measured controls and exact inputs.
