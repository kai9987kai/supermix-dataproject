# As-of ledger reconciliation

This CC0-1.0 synthetic benchmark uses game points, not financial or personal records. Given shuffled tables of entries and revisions and a query naming an account, cutoff and threshold, reconstruct the as-of balance and decide whether it meets the threshold. Entries start active; the latest eligible void or restore decides inclusion. Cutoffs include events exactly at that time. Points can be positive or negative.

Each group crosses a ledger and its account-swapped counterpart with queries for both accounts. Each ledger, each query, and each ledger with the cutoff and threshold but no account has a 50% ceiling for the **binary verdict** on every split. This is an exact input-masking control, not the accuracy of a trained model. The 8,000 rows are 2,000 groups; exact ledgers (including row permutations and account swaps) are split-disjoint. Train/validation/test have 6,000/1,000/1,000 rows. Half the test rows use 14 entries and 8 revisions instead of 6 entries and 4 revisions and have longer revision histories.

Use only input_json at inference. Report balance exact match or absolute error, verdict accuracy, and the fraction of groups whose four verdicts are all correct, separately on standard and extended test rows. Labels are checked with an independent per-entry latest-revision oracle. The dataset does not represent real accounting practices.

Regenerate with `python ledger_reconciliation.py`. Run the targeted checks with `python -m unittest discover -s tests -p test_ledger_reconciliation.py`.

## Test shortcut baselines

These are rule-based binary verdict scores, not model results and not masking ceilings.

| Rule | Standard | Extended |
| --- | ---: | ---: |
| Ignore all revisions | 74.0% | 77.2% |
| Ignore the cutoff | 59.6% | 68.8% |
| Apply voids but ignore restores | 73.2% | 90.8% |

The last shortcut is strong on the extended cohort. Report balance exact match and all-four group accuracy alongside verdict accuracy; the verdict alone can overstate successful reconstruction.
