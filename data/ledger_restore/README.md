# Ledger restoration timing

This CC0-1.0 challenge contains synthetic game-point ledgers, not financial or personal records. Compute an exact as-of balance and whether it meets a requested minimum. Each matched pair keeps the postings, account, cutoff, threshold, and revision order in the displayed table fixed. Only the timestamps of two final restorations (one per account) change, moving them to opposite sides of the cutoff. Restoring some postings raises a balance; restoring others lowers it. "At cutoff" counts as on time.

The 9,600 examples come from 1,200 split-disjoint scenario groups, with 7,200 train, 1,200 validation and 1,200 test rows. Each scenario has eight rows: two timings, two account-name assignments and two queried accounts. Half the test rows double the ledger length (16 versus 8 postings), adding an earlier restore and second void for each revised entry. Both members of each pair stay in the same split. Previous v20 examples remain unchanged.

The deterministic ignore-restores baseline has 50% verdict accuracy and 0% both-correct pair accuracy in all three splits. This is a measured shortcut baseline, not the score of a trained model or a guarantee against all shortcuts. The generator deliberately selects timing-sensitive cases, so it is not representative of ordinary ledgers. Use exact balance, verdict, and both-correct pair accuracy; to recover pairs in a split, group by the opaque group ID and equal input entries and query. Use only input_json at inference.

Rebuild with `python ledger_restore.py` and run `python -m unittest discover -s tests -p test_ledger_restore.py`.
