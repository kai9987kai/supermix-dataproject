# Finance: all-in installment quotes

Synthetic CC0 examples using fictional terms, not real products.
Compare the all-in total of each offer after separately enforcing a
cap on upfront charges and a cap on the largest monthly payment.
Add setup, recurring and final fees at their stated points. The correct
answer may be that neither option qualifies. Break exact ties by offer ID.

Each four-row group crosses two quote tables with two monthly caps.
Removing either input caps exact structured accuracy at 50%.
Half of test has longer terms (shorter offer: 10–13 months, vs 4–7
in training) plus a closing fee on the final bill. Report offer
selection and exact money fields separately: getting the winner right
doesn't prove that the amounts were calculated correctly.

4,800 train / 800 validation / 800 test. See baseline.json for the
fees-omitted shortcut. No interest-rate forecasts, consumer data,
borrowing recommendations, or real-world eligibility claims.

Rebuild with `python finance_benchmarks.py`.
