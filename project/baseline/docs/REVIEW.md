# Verification and review

## Technical reviews

Two independent read-only reviewers (technical_a and technical_b) inspected the specification, assignment, implementation and English code explanation. They checked the query split and output contract against the official data. Their initial review covered the executable state used for the cold training run. Both subsequently checked the final checkpoint and 63,546-row submission.

| Finding | Disposition and check |
|---|---|
| A partially overwritten checkpoint could associate old metadata with new weights. | Weights are content-addressed. The loader verifies the SHA-256. The manifest is replaced atomically after publishing weights and metrics. The analysis program verifies matching checkpoint metadata. A temporary corrupted weight file was rejected in a targeted check. |
| The feature cache depended on file contents but omitted the actual training/test row order. | Added an ordered pair digest to the cache name and model manifest. Reversing two query/document pairs changes this digest. For the cold-run cache, reconstructed the producer's order independently from all 523,576 official pairs and verified equality before indexing it under the new key. |
| Four threads were explicitly set for embedding and model fitting. Pool construction and prediction used library defaults in the measured run. | The report describes the measured CPU run; the code now passes the thread limit explicitly to Pool construction and each predict call. |
| Local assignment copy differs from the original course wording. | SPEC records the migration to ASSIGNMENT.md, refreshed competition link and removal of the requested wording. |

The reviewers' focused follow-ups confirmed these fixes and independently checked the saved hashes, object coverage and/or split counts. The original weights were published under their verified content hash without modifying their bytes.

## Checks on the official result

- Seeded split: 10,181 fit, 2,181 selection and 2,181 holdout queries. The corresponding pair counts are 322,486, 68,732 and 68,812. Normalized query texts do not overlap across these splits or with the test queries.
- The model trained on all 460,030 labelled pairs after selection. The final CSV has the specified header and one finite score for each of the 63,546 unique ObjectIds. Identifier order agrees with both objects.csv and the sample. Saved-checkpoint replay and a separate complete refit of all four systems using the verified feature cache each produced a byte-identical file. SHA-256 is recorded in README.md.
- Repeating the selected fit with the original fit subset in analyze.py reproduced both the selected model and the baseline holdout means within absolute tolerance 1e-10. The shared HW2 implementation's 12 existing tests passed.
- The PowerPoint package passed structural, font, layout, native table and import checks. Each of the seven pages was rendered via LibreOffice and inspected. Notes and sources were extracted from all seven slides. Internal documentation links resolve. The standalone presentation is the PPTX.
- No Kaggle submission or publication was performed. The official leaderboard score is unknown.

## Human-reader review

A fresh-context, read-only colleague (reader) reviewed README, CODE_EXPLANATION, REPORT, the original task and template, all seven rendered slides and notes, all four illustrations and their descriptions. They traced claims to the code, model JSON and official data. The temporary PDF was a rendering of the PowerPoint for inspection.

Three local wording or command changes followed. The README now writes a reproduction run to a separate run/ directory, identifies the course plan as a template, and slide 5 describes the holdout comparison without a chronological assertion about the code. The revised deck passed the package and layout checks again. The revised slide was rendered and compared with the previous export.

The same reader checked the three localized corrections and returned «РЕШЕНИЕ: удовлетворён». The six unaffected slides had pixel-identical final renders.
