# GTE epoch selection and full fit

Run thirty epochs of the existing GTE listwise training protocol from its pinned pretrained checkpoint. Keep the seed-2026 query split and the 96-token inputs. Evaluate every epoch on the entire validation set and retain the earliest maximum nDCG@10. Start again from the upstream weights, fit all labelled queries for that selected duration and export the competition submission. Keep separate receipts, checkpoints and outputs from the older ten-epoch experiment. Verify exact epoch coverage, selection provenance, checkpoint reload and every official CSV row.
