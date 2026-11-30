# ASL fingerspelling — automatic hand-crop ablation

This experiment extends the official [MediaPipe samples](https://github.com/google-ai-edge/mediapipe-samples) fork with a still-image classification study. **All upstream sample files remain unchanged.** The new code lives under `examples/asl_letter_ablation/`.

## Research question

How does adding MediaPipe automatic hand cropping change top-1 letter classification accuracy for a fixed pretrained ASL EfficientNet-B0 classifier on the same public validation images?

| Condition | Input to classifier | Output |
|---|---|---|
| Full frame (baseline) | Original image | Top-1 class from 26 output labels |
| Automatic hand crop | MediaPipe hand bounding box with margins of 0%, 10%, 20%, 25%, 30%, 40%, and 50% | Top-1 class from the same 26 output labels |

We evaluate ground-truth letters A, B, C, D, E, F, L, O, R, S, V, Y. A predicted letter outside this 12-letter subset is counted as wrong; detection failures in the crop condition also count as wrong. The model weights, image processor, and image list are held fixed.

**Primary metric:** top-1 accuracy (%) = correct / evaluated images × 100. Secondary: hand-detection failure rate and, if manually annotated, accuracy by plain/cluttered background.

## External model and data

- **Classifier:** [abdollahhh/asl-sign-language-efficientnet-b0](https://huggingface.co/abdollahhh/asl-sign-language-efficientnet-b0), fixed pretrained 26-letter EfficientNet-B0 checkpoint.
- **Hand detector:** [MediaPipe Hand Landmarker](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker), single-image inference. No ground-truth bounding box is used for inference.
- **Data:** [University of Waikato ASL Letters](https://datasets.cms.waikato.ac.nz/ufdl/american-sign-language-letters/) in Pascal VOC format (original images plus annotations).

**Limitations:** This public dataset does not supply verified signer IDs or independently held-out background settings. The train/validation/test image split therefore does **not** support claims about unseen signers or independently novel backgrounds. Accuracy on the public validation set must not be described as such. Background metrics are omitted until photographs have been annotated by observation. No training or fine-tuning is performed.

## Run in Google Colab

Open [notebooks/ASL_Ablation_Colab.ipynb](notebooks/ASL_Ablation_Colab.ipynb) in Colab and run its cells in order. The first code cell clones this fork into `/content/cs117-asl-ablation` if necessary and enters this experiment folder. Use the evaluation's measured output, not published performance figures or test mocks.

## Command-line reproduction

From the fork root:

```bash
cd examples/asl_letter_ablation
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

python scripts/download_data.py
python scripts/prepare_dataset.py
python scripts/smoke_test.py --check-crops --output results/smoke_test.txt
python scripts/evaluate.py --split val --method full --output results/baseline_val.json
python scripts/evaluate.py --split val --method crop --crop-margin 0.25 --output results/crop_val.json
for margin in 000 010 020 030 040 050; do
  python scripts/evaluate.py --split val --method crop --crop-margin "$(python -c "print(int('$margin') / 100)")" --output "results/crop_margin_${margin}_val.json"
done
python scripts/report_results.py
```

From the repository root, the baseline results are in [`examples/asl_letter_ablation/results/baseline_val.json`](results/baseline_val.json), with per-image predictions in [`examples/asl_letter_ablation/results/baseline_val_predictions.csv`](results/baseline_val_predictions.csv). All crop JSON and prediction CSV files are in `examples/asl_letter_ablation/results/`; see the table below for the run filenames. The original `main_table.csv` is a baseline-versus-25%-crop comparison, not the complete sweep. Commit the **actual measured** JSON and prediction CSV; the project data and model weights stay untracked.

Optional background analysis: generate `docs/background_audit.csv` with `python scripts/make_background_sheet.py --split val`; visually inspect and label images, apply with `python scripts/apply_background_sheet.py`, then rerun both methods. Do not infer background labels from model predictions.

## Completed validation results

All runs use the identical 110 validation image paths, 12 ground-truth letters, frozen classifier and 26-label prediction space. The same 21 images fail hand detection in all seven crop runs (19.09%); those failures count as incorrect in overall accuracy. The detected-only column compares **the same 89 images** for every condition, including the full-frame baseline.

| Condition | Correct / 110 | Overall accuracy | Correct / 89 detected | Detected-only accuracy | Result JSON (under `examples/asl_letter_ablation/results/`) |
|---|---:|---:|---:|---:|---|
| Full frame | 50 | 45.45% | 40 | 44.94% | [baseline_val.json](results/baseline_val.json) |
| 0% crop | 40 | 36.36% | 40 | 44.94% | [crop_margin_000_val.json](results/crop_margin_000_val.json) |
| 10% crop | 44 | 40.00% | 44 | 49.44% | [crop_margin_010_val.json](results/crop_margin_010_val.json) |
| 20% crop | 42 | 38.18% | 42 | 47.19% | [crop_margin_020_val.json](results/crop_margin_020_val.json) |
| 25% crop | 46 | 41.82% | 46 | 51.69% | [crop_val.json](results/crop_val.json) |
| 30% crop | 45 | 40.91% | 45 | 50.56% | [crop_margin_030_val.json](results/crop_margin_030_val.json) |
| 40% crop | 40 | 36.36% | 40 | 44.94% | [crop_margin_040_val.json](results/crop_margin_040_val.json) |
| 50% crop | 40 | 36.36% | 40 | 44.94% | [crop_margin_050_val.json](results/crop_margin_050_val.json) |

### Interpretation and uncertainty

- No crop margin exceeded the full-frame baseline in overall observed validation accuracy. The best observed crop margin (25%) was four correct images behind the baseline (−3.64 percentage points).
- Among the 89 images where detection succeeded, the 25% crop got 46 correct versus 40 for the full frame (51.69% vs. 44.94%). The full frame additionally got 10 of the 21 missed-hand images correct. Thus the six net gains on detected images were outweighed by ten lost correct predictions on missed detections.
- A retrospective fallback using 25% crop predictions when detection succeeded and full-frame predictions otherwise would yield 56/110 (50.91%). This is calculated from existing predictions, not an independently evaluated or deployed pipeline; the margin was selected on validation.
- **Duplicate audit:** grouping the 110 validation filenames by basename prefix before `.rf.` yields 101 apparent source-name groups. Nine groups have two variants each: A8, B11, B7, C18, F23, O9, V7, Y15, and Y4. Equal weighting of these groups (average correctness within each group, then across groups) gives 46.53% for full frame and 41.58% for the 25% crop; the ranking is unchanged. This is a filename-based proxy, not a verified source identity or a cross-split duplicate audit.
- **Uncertainty:** a paired percentile bootstrap resampling the 101 apparent source-name groups with replacement (20,000 replicates; seed 117, 32-bit LCG with multiplier 1664525 and increment 1013904223) gives an approximate 95% interval of −14.9 to +4.5 percentage points for the equal-group-weighted 25%-crop minus full-frame accuracy difference. It includes zero. This is exploratory because groups may not be independent and the margin was selected on validation. The data do not establish a reliable advantage or disadvantage on new images.
- Next steps: audit source identities across splits, evaluate a prespecified crop/fallback condition on independent source groups, and verify performance on new signers and backgrounds. No held-out test result is claimed.

## Provenance and attribution

This fork retains the official Google sample repository and license. The ASL-specific classifier integration, evaluation, data tools, tests, and notebook are added in this subdirectory; see [CONTRIBUTION.md](CONTRIBUTION.md) for a file-by-file inventory. The classifier weights and public ASL dataset are independently sourced from the links above and downloaded at runtime. ChatGPT was used to assist code scaffolding and documentation; real inference and accuracy results must be independently executed.
