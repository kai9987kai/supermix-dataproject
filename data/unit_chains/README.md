# Exact unit conversion chains

Each example contains a shuffled table of fictional unit conversion ratios, a starting amount, and a destination unit. A rule [A,B,n,d] means one A equals n/d B. Rules are reversible. Return a reduced fraction and the ordered path of units. Two off-path rules act as distractors. This is synthetic arithmetic, not a real measurement standard.

The 8,000 examples come from 2,000 split-disjoint catalog groups. Train, validation, and test contain 6,000, 1,000, and 1,000 examples. Each group crosses forward and reverse queries with two catalogs differing in one on-path ratio; a single answer cannot be correct for both variants of a query. Half of test requires three to five hops instead of the one or two seen in training and validation. Gold labels are constructed from exact rational products and independently checked by graph traversal.

A two-hop solver covers 100% of training and validation but only 50% of test. An oracle-assisted frozen-rate control uses the first variant's correct answer for both variants of each paired query: it scores 50% per row and 0% on both-correct pairs. That is a diagnostic control, not a trained model result. Report exact rational value, exact path, and both-correct pair accuracy for each length separately. Pair rows by the opaque group ID and equal input query; provide only input_json at inference.

Regenerate with `python unit_chains.py`. Original synthetic data, CC0-1.0.
