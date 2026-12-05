# Finance: invoice allocation at a cutoff

Original synthetic CC0 examples. Join receipt IDs to allocation rows
and apply only eligible payments and credits to the requested invoice.
Amounts are exact integer cents, dates are fictional day numbers, and
no real invoices, firms or payment records are used.

Output fields are paid, credit, remaining principal and status.
An allocation counts if its receipt posted on or before the cutoff.
A positive balance is overdue only after the due day. Do not treat
a receipt's whole amount as payment for one invoice when it is split.

Each group crosses two allocation tables (same underlying receipt
totals) with two cutoff dates. With either factor missing, exact
structured accuracy is capped at 50% within the matched design,
and no whole group can be answered. The dates-ignored shortcut
scores 50% exact on test; replay with the complete input verifies
all labels. These are not trained-model scores.

4,800 train / 800 validation / 800 test. Half of test shares receipts
across 4–6 invoices, versus 2 in training, and uses later cutoffs.
Rebuild with `python invoice_allocations.py`.
