# Workflow demonstrations and outage recovery

These two synthetic CC0 configurations use a one-workpiece workshop simulator. Each action moves the workpiece between named states at a positive cost. A step is invalid when its station is unavailable. There are two processing lines and irrelevant side branches.

- **workflow_imitation:** 2,400 complete demonstrations, with transition traces and costs. Train on the full action list or turn each transition into a next-action example. For the latter, update the current state using completed actions only; never supply the future trace.
- **workflow_recovery:** 4,800 counterfactual decisions after a completed prefix. Both members of a pair give the same previous plan and current state; only the unavailable station changes. One outage invalidates the original path; the other does not. The best choice is not always to change plans.

Each of 2,400 scenarios contributes one demonstration and two recovery rows. Train, validation, and test get 1,600, 400, and 400 scenarios, respectively. A scenario's topology-and-cost signature ignores public action and state names; it cannot recur across splits. The test-only long-backup cohort has 200 scenarios. Its alternate line takes six to eight steps, versus three to five in the standard cohort. The released group IDs are scoped to each configuration; use them to score pairs within recovery, not to join the two configs.

## Train and score

Load either configuration from the public Hugging Face dataset. Parse the JSON strings, use input as the prompt, and supervise on the target's actions. To test decisions, feed only input_json. In recovery, the previous plan in the input is context, not necessarily the correct continuation. To evaluate checkpoints, report successful replay, optimal replay and both-cases success grouped by group, including the long-backup slice separately.

The GitHub generator exposes workflow.score(input, predicted_actions), which accepts any valid, minimum-cost alternative. Reference plans are built by shortest-path search and checked with independent edge relaxation and exact replay. Blindly replaying the original plan succeeds on 50% of recovery rows and both sides of 0% of pairs. Those are simulator controls, not learned-model results. The workshop is synthetic with no real-world station, device, or service interactions.
