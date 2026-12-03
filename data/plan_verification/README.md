# Workflow plan verification

This CC0 configuration adds 4,800 paired synthetic audit examples derived from the 2,400 existing workflow scenarios. Train has 3,200 rows, validation 800 and test 800. The audit changes the learning objective, not the number of independent workshops. All rows stay in their source scenario's split.

A model receives the workflow, current state, goal, available budget and a proposed action list. It predicts acceptance, the reason, the first failing action index (zero-based; null for end-of-plan verdicts), and accumulated executed cost. Acceptance requires reaching the goal within budget; it does not require the cheapest route. Either the direct or backup route can be valid.

Each pair has one valid and one invalid case. Only one field changes: the unavailable station, the order of two adjacent actions, or the allowed budget. Plans within a pair have identical lengths. Rejection reasons are balanced within each split. The test-only long-backup scenarios are inherited from the parent workflow suite.

Use input_json for inference; targets and metadata must stay out of the prompt. Score binary accuracy, macro-average accuracy across rejection reasons, first-error localisation on action failures, cost error, and both-cases correctness grouped by group. Dataset group IDs are scoped to this configuration in the public export. The length-only upper bound for binary accuracy is 50% by row and 0% for correctly classifying both sides of a pair. That is a dataset control, not a trained-model result. These synthetic cases do not validate real-world decision-making.
