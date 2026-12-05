# Finance: cash-flow timing

Synthetic CC0 examples, using integer cents and fictional transactions.
Calculate the closing balance, lowest daily balance (including opening)
and the first day with a negative end-of-day balance. Net same-day
entries before checking shortfalls. Table rows can be out of order.

Each matched group crosses two opening balances with an otherwise
identical receipt paid before or after an invoice. Timing leaves the
closing balance unchanged but can change the minimum and shortfall.
Removing opening balance or the event table caps exact structured
accuracy at 50% on the matched examples.

4,800 train / 800 validation / 800 test. Half of test has a 15–20
day window and a late invoice; train uses 7–10 day windows.
A closing-balance-only solver achieves 50% exact structured test
accuracy. This is a model benchmark, not cash-flow advice.

Rebuild with `python finance_benchmarks.py`.
