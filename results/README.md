# Final evidence

The twelve original inference JSONs and per-image CSVs are copied unchanged from the project subdirectory. The [root README](../README.md) maps every reported experimental result to a command and its saved outputs.

- `validation_sweep.csv` and `validation_accuracy.svg`: all seven validation crop margins and full-frame baseline.
- `expanded_table.csv`, `expanded_analysis.json`: split and pooled accuracies, matched detected-only scores, retrospective fallback and paired bootstrap.
- `source_group_audit.csv`: apparent source filename groups and cross-split overlap.
- `failure_examples.csv`: verified example image paths and predictions. The original presentation thumbnails are preserved in `presentation_failure_examples.jpg`; [failure_examples.png](failure_examples.png) is the regenerated labeled representative photo panel, reproducible using the analysis command with `--image-root .`.
- `main_table.csv`: legacy two-condition validation summary. N/A denotes unmeasured background-specific accuracy (or an inapplicable detection metric).
- `reproduction_comparison.csv`: recorded accuracy and exact prediction comparison for all twelve runs, transcribed from the successful Colab output; the notebook regenerates it directly.
- `smoke_test.txt`: real-image integration check, not a benchmark.

The full Colab rerun on December 6, 2026 reproduced all twelve accuracies, image-level predictions and detection outcomes exactly, as well as the aggregate analysis. Fallback is a calculation from paired measured predictions, not a separate inference run.
