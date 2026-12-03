# Verification of the repository layout

The reference snapshot is `9eafc37`. Both saved checkpoints and submissions come from that snapshot.

- Replayed CatBoost from its new experiment directory on CPU and MiniLM from the repository root on Apple MPS. Compared both regenerated 63,546-row CSV files byte for byte with their published copies.
- Compared all 18 CSV, model, measurement, image and presentation files with their Git objects at the reference snapshot. All matched.
- Checked the local Markdown targets in the repository homepage, project materials and workflow notes. Checked CLI startup for both analysis scripts and resolved the nested requirements with an offline pip dry run in the existing environment.
- Independent read-only reviewers `layout_review_a` and `layout_review_b` checked the spec, implementation, checkpoints, documentation and links. Neither found an actionable defect. The legacy baseline CLI has moved from `project/solution.py` to `project/baseline/solution.py`. The current MiniLM CLI keeps its original path.
- Reproduced the standalone MiniLM comparison through the analysis CLI on Apple MPS. Its JSON output matched the original measurements byte for byte.
- Fresh reader `layout_reader` checked the navigation and its companion material, including both reports, both decks and their speaker notes. Following two suggestions, the MiniLM guide now links directly to the relocated baseline, and the layout explanation specifies that each experiment uses its own original weights and features. The reader rechecked both changes and reported the questions resolved.
