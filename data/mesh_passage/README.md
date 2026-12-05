# Mesh passage: 3D geometry + motion + instructions

Original CC0 toy data. Each input has a numerical indexed triangle
mesh and a trajectory of 3D points. Find the first observed frame
inside or on either disconnected box, or return null. This is discrete
point contact, not continuous collision detection or a physics engine.

Two axis-aligned box components form a narrow gap. The mesh uses
shuffled vertex and triangle indices. Each four-row group crosses
two gap placements with two possible tracks. The mesh variants
share the same overall bounds, so replacing the entire mesh with
one bounding box scores only 50%. With the mesh or trajectory
missing, exact row accuracy is capped at 50% within each group
and complete-group accuracy is 0%. The rule text is held fixed.

4,800 train / 800 validation / 800 test. Half of test sees the first
possible contact at indices 7–10, while training uses indices 2–3.
The component-based exact solver replays every row. Use input only;
score exact frame (including null) and full-group accuracy.

Rebuild with `python multimodal_pairs.py`.
