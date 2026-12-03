# Real forecasting snapshots

Two CC BY 4.0 datasets from the UCI Machine Learning Repository:

- L. Candanedo (2017), [Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G). The model gets 12 historical ten-minute appliance-energy readings and predicts the single ten-minute reading one hour after the final input. The target is not total energy consumed over the hour.
- H. Fanaee-T (2013), [Bike Sharing](https://doi.org/10.24432/C5W894). The model gets 12 historical hourly total rental counts and predicts the next hour's count. Future weather and the constituent casual/registered counts are not used.

Both snapshots adapt the original data into overlapping forecasting windows. Each continuous source is divided chronologically by source row (70% train, 15% validation, remainder test) *before* windowing. A window and its target must fit completely within its split. Windows with missing intervals are excluded, and no values are interpolated or rescaled. Source timestamps are used as published, without inferring a timezone.

Read the gzip-compressed JSONL with `gzip.open(path, "rt", encoding="utf-8")`. Give a model only `input`; `target.value` is supervision and timestamps are bookkeeping. Each shard's manifest entry includes exact source boundaries, SHA-256, and mean absolute error for the **last-value persistence baseline**, in that source's units. The baseline is a reference, not a SUPERMIX result. Report the two sources separately, and don't treat overlapping evaluation windows as independent draws.

Run `python timeseries.py verify` for offline validation or `python timeseries.py import` to rebuild from the two pinned public archives. The snapshots are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); preserve attribution and note the transformations when redistributing.
