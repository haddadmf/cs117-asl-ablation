# CS117 — Does Cropping the Hand Help an ASL Classifier?

## Summary
We tested whether automatic MediaPipe hand cropping improves a frozen pretrained EfficientNet-B0 ASL classifier on 12 static letters. Across 791 images, full-frame accuracy was 45.51% (360/791) and 25% cropping was 41.97% (332/791); a retrospective fallback would yield 50.32% (398/791). On the same 624 detected images, crop accuracy was 53.21% versus 47.12% full frame, but detection failures outweighed the gain.

## Code map
The upstream MediaPipe fork layout is retained. Only files added or changed for this project are listed.

| Path | Purpose |
|---|---|
| examples/asl_letter_ablation/src/asl_project/inference.py | Load frozen checkpoint and processor; batched 26-way classification |
| examples/asl_letter_ablation/src/asl_project/crop.py | MediaPipe landmarks and adjustable crop |
| examples/asl_letter_ablation/src/asl_project/metrics.py | Crop geometry and accuracy/failure metrics |
| examples/asl_letter_ablation/scripts/download_data.py | Download public VOC archive |
| examples/asl_letter_ablation/scripts/prepare_dataset.py | Build reproducible labeled manifest |
| examples/asl_letter_ablation/scripts/evaluate.py | Run baseline or crop, save measured JSON and predictions |
| examples/asl_letter_ablation/scripts/smoke_test.py | Real-image integration check |
| examples/asl_letter_ablation/scripts/report_results.py | Two-condition validation table; background accuracy marked not evaluated |
| examples/asl_letter_ablation/scripts/analyze_final.py | Reproduce final tables, chart, matched analysis, duplicate audit and bootstrap |
| examples/asl_letter_ablation/scripts/make_background_sheet.py, apply_background_sheet.py | Optional manual background audit; not used in final results |
| examples/asl_letter_ablation/tests/ | Unit tests for scoring, geometry, manifest and evidence output |
| examples/asl_letter_ablation/notebooks/ASL_Ablation_Colab.ipynb | Full Colab reproduction of all 12 experiments, output comparison and statistical analysis |
| requirements.txt, examples/asl_letter_ablation/requirements.txt | Pinned dependency setup |
| results/ | Root-level evidence, with original copies retained under examples/asl_letter_ablation/results/ |
| CONTRIBUTIONS.md | Per-person contributions and commit evidence |
| UPSTREAM_README.md | Original root README preserved |

## Borrowed code, models, and data
| Source | Use |
|---|---|
| [MediaPipe samples fork](https://github.com/google-ai-edge/mediapipe-samples), [fork base 46d60d6](https://github.com/google-ai-edge/mediapipe-samples/commit/46d60d66baf21ae91977c488ea0875f0e13c4d2b) | Original layout and source unchanged; root README replaced for submission and preserved separately. New ASL experiment isolated in `examples/asl_letter_ablation/`. |
| [MediaPipe Hand Landmarker](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker), [v1 task checkpoint](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) | Pretrained landmarks, image mode, one hand, minimum detection confidence 0.5; custom box and margin, no ground-truth box used in inference. |
| [ASL EfficientNet-B0](https://huggingface.co/abdollahhh/asl-sign-language-efficientnet-b0) | Frozen 26-class pretrained classifier and image processor downloaded from Hugging Face. No fine-tuning. |
| [Waikato ASL Letters](https://datasets.cms.waikato.ac.nz/ufdl/american-sign-language-letters/), [VOC archive](https://datasets.cms.waikato.ac.nz/ufdl/data/american-sign-language-letters/american-sign-language-letters-voc.zip) | Public images and letter labels; the supplied bounding boxes are not used at inference. Download at runtime. |
| [Transformers](https://huggingface.co/docs/transformers/), [PyTorch](https://pytorch.org/docs/stable/index.html), [Pillow](https://pillow.readthedocs.io/) | Inference/tensor/image-processing dependencies, not copied into src. |
| [ChatGPT](https://chatgpt.com/) | Substantial assistance writing/scaffolding functions in examples/asl_letter_ablation/src/asl_project/{inference,crop,metrics}.py, examples/asl_letter_ablation/scripts/ (download, prepare, evaluate, smoke, report, background tools, final analysis), examples/asl_letter_ablation/tests/, Colab notebook, analysis and documentation. Team independently ran real inference. |

No upstream MediaPipe source file was modified.

## Setup and experiments

[Open the complete reproducibility notebook in Colab](https://colab.research.google.com/github/haddadmf/cs117-asl-ablation/blob/main/examples/asl_letter_ablation/notebooks/ASL_Ablation_Colab.ipynb), or follow the commands below. The notebook saves fresh outputs separately and checks them against the committed measurements.

Python 3.11/3.12, GPU optional. Pins are the environment verified in a fresh Colab run on December 6, 2026 (Python 3.12.13, Tesla T4, TensorFlow removal as described below), not a recovered historical Colab lockfile. From a terminal:

```bash
git clone --depth 1 https://github.com/haddadmf/cs117-asl-ablation.git
cd cs117-asl-ablation
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cd examples/asl_letter_ablation
python -m unittest discover -s tests -v
python scripts/download_data.py
python scripts/prepare_dataset.py
```

In Colab, open Runtime > Change runtime type, select a Python 3.12 runtime version (2026.07 or 2026.04 if available), optionally select T4 GPU, and verify `python --version` before installing. The default Python 3.13 runtime is incompatible with pinned torchvision 0.20.1 and MediaPipe 0.10.21. Clone then install the root requirements in that fresh runtime. In Colab only, remove the preinstalled TensorFlow packages using `%pip uninstall -y tensorflow tensorflow-cpu tensorflow-intel` (the project uses PyTorch and MediaPipe Tasks, not TensorFlow; TensorFlow 2.20 conflicts with the pinned protobuf and can break MediaPipe's optional import). Restart the session when prompted, then verify the dependencies in a new cell with `!python -c "import torch, torchvision, mediapipe, transformers, numpy, PIL; print('All imports successful'); print('GPU available:', torch.cuda.is_available())"`. This import check passed on Python 3.12.13 with a Tesla T4 after TensorFlow removal. Do not reset/delete the runtime, which would discard installed packages. Then enter `examples/asl_letter_ablation/`. See [Colab runtime versions](https://research.google.com/colaboratory/runtime-version-faq.html). Commands below assume `examples/asl_letter_ablation/` as the working directory. Dataset and checkpoints are public, downloaded automatically (the Waikato VOC archive is listed as 23 MB; the model card lists approximately 15.6 MB of weights). Output paths use the top-level results/. The 12 labels are A B C D E F L O R S V Y; all 26 model outputs remain enabled. Detection failures count as wrong.

Quick real-inference check (three examples; not benchmark accuracy), or one image per letter for a short pair:

```bash
python scripts/smoke_test.py --check-crops --output ../../results/smoke_test.txt
python scripts/evaluate.py --split val --method full --max-per-letter 1 --output ../../results/quick_baseline.json
python scripts/evaluate.py --split val --method crop --crop-margin 0.25 --max-per-letter 1 --output ../../results/quick_crop.json
```

Validation sweep and expanded experiment (independently runnable commands):

```bash
python scripts/evaluate.py --split val --method full --output ../../results/baseline_val.json
python scripts/evaluate.py --split val --method crop --crop-margin 0.00 --output ../../results/crop_margin_000_val.json
python scripts/evaluate.py --split val --method crop --crop-margin 0.10 --output ../../results/crop_margin_010_val.json
python scripts/evaluate.py --split val --method crop --crop-margin 0.20 --output ../../results/crop_margin_020_val.json
python scripts/evaluate.py --split val --method crop --crop-margin 0.25 --output ../../results/crop_val.json
python scripts/evaluate.py --split val --method crop --crop-margin 0.30 --output ../../results/crop_margin_030_val.json
python scripts/evaluate.py --split val --method crop --crop-margin 0.40 --output ../../results/crop_margin_040_val.json
python scripts/evaluate.py --split val --method crop --crop-margin 0.50 --output ../../results/crop_margin_050_val.json
python scripts/evaluate.py --split test --method full --output ../../results/baseline_test.json
python scripts/evaluate.py --split test --method crop --crop-margin 0.25 --output ../../results/crop_test.json
python scripts/evaluate.py --split train --method full --output ../../results/baseline_train.json
python scripts/evaluate.py --split train --method crop --crop-margin 0.25 --output ../../results/crop_train.json
```

Full train-split runs may exceed ten minutes on CPU; use quick checks first. Reproduce all numerical analysis directly from the committed results without downloading models or images:

```bash
python scripts/analyze_final.py --results ../../results
# Optional representative failure photo panel after dataset download:
python scripts/analyze_final.py --results ../../results --image-root .
```

## Results
Each result below links to its producing command and saved output; commands run from `examples/asl_letter_ablation/`. All inference JSONs have a companion per-image prediction CSV.

| Presentation result | Produced by | Saved output (root paths) |
|---|---|---|
| Slide 3 baseline 45.45%, 50/110 | `python scripts/evaluate.py --split val --method full --output ../../results/baseline_val.json` | [JSON](results/baseline_val.json), [predictions](results/baseline_val_predictions.csv) |
| Slide 5 0% crop 36.36% | `python scripts/evaluate.py --split val --method crop --crop-margin 0 --output ../../results/crop_margin_000_val.json` | [JSON](results/crop_margin_000_val.json), [CSV](results/crop_margin_000_val_predictions.csv) |
| Slide 5 10% crop 40.00% | `python scripts/evaluate.py --split val --method crop --crop-margin 0.10 --output ../../results/crop_margin_010_val.json` | [JSON](results/crop_margin_010_val.json), [CSV](results/crop_margin_010_val_predictions.csv) |
| Slide 5 20% crop 38.18% | `python scripts/evaluate.py --split val --method crop --crop-margin 0.20 --output ../../results/crop_margin_020_val.json` | [JSON](results/crop_margin_020_val.json), [CSV](results/crop_margin_020_val_predictions.csv) |
| Slide 5 25% crop 41.82% | `python scripts/evaluate.py --split val --method crop --crop-margin 0.25 --output ../../results/crop_val.json` | [JSON](results/crop_val.json), [CSV](results/crop_val_predictions.csv) |
| Slide 5 30% crop 40.91% | `python scripts/evaluate.py --split val --method crop --crop-margin 0.30 --output ../../results/crop_margin_030_val.json` | [JSON](results/crop_margin_030_val.json), [CSV](results/crop_margin_030_val_predictions.csv) |
| Slide 5 40% crop 36.36% | `python scripts/evaluate.py --split val --method crop --crop-margin 0.40 --output ../../results/crop_margin_040_val.json` | [JSON](results/crop_margin_040_val.json), [CSV](results/crop_margin_040_val_predictions.csv) |
| Slide 5 50% crop 36.36% | `python scripts/evaluate.py --split val --method crop --crop-margin 0.50 --output ../../results/crop_margin_050_val.json` | [JSON](results/crop_margin_050_val.json), [CSV](results/crop_margin_050_val_predictions.csv) |
| Slide 6 test baseline | `python scripts/evaluate.py --split test --method full --output ../../results/baseline_test.json` | [JSON](results/baseline_test.json), [CSV](results/baseline_test_predictions.csv) |
| Slide 6 test crop | `python scripts/evaluate.py --split test --method crop --crop-margin 0.25 --output ../../results/crop_test.json` | [JSON](results/crop_test.json), [CSV](results/crop_test_predictions.csv) |
| Slide 6 train baseline | `python scripts/evaluate.py --split train --method full --output ../../results/baseline_train.json` | [JSON](results/baseline_train.json), [CSV](results/baseline_train_predictions.csv) |
| Slide 6 train crop | `python scripts/evaluate.py --split train --method crop --crop-margin 0.25 --output ../../results/crop_train.json` | [JSON](results/crop_train.json), [CSV](results/crop_train_predictions.csv) |
| Slide 5 validation sweep figure | `python scripts/analyze_final.py --results ../../results` | [validation_sweep.csv](results/validation_sweep.csv), [validation_accuracy.svg](results/validation_accuracy.svg) |
| Slides 3, 5–7 expanded table, conditional accuracy, fallback, bootstrap | `python scripts/analyze_final.py --results ../../results` | [expanded_analysis.json](results/expanded_analysis.json), [expanded_table.csv](results/expanded_table.csv) |
| Slides 6–7 duplicate audit and 520-image sensitivity analysis | `python scripts/analyze_final.py --results ../../results` | [source_group_audit.csv](results/source_group_audit.csv), [expanded_analysis.json](results/expanded_analysis.json) |
| Slide 7 representative failure examples | `python scripts/analyze_final.py --results ../../results`; optional `python scripts/analyze_final.py --results ../../results --image-root .` | [failure_examples.csv](results/failure_examples.csv); [original slide photo thumbnails](results/presentation_failure_examples.jpg); [regenerated failure panel](results/failure_examples.png) |
| Integration check | `python scripts/smoke_test.py --check-crops --output ../../results/smoke_test.txt` | [smoke_test.txt](results/smoke_test.txt) |

| Split | N | Full frame | 25% crop | Calculated fallback |
|---|---:|---:|---:|---:|
| Validation | 110 | 45.45% | 41.82% | 50.91% |
| Test | 116 | 47.41% | 43.97% | 50.00% |
| Train (unused for training) | 565 | 45.13% | 41.59% | 50.27% |
| All | 791 | 45.51% | 41.97% | 50.32% |
| Source names absent from validation | 520 | 44.04% | 41.35% | 48.85% |

MediaPipe missed 167/791 (21.11%); full frame classified 66 of these correctly. Among the same 624 detected images, crop got 332 (53.21%) and baseline 294 (47.12%). Fallback is computed from saved predictions, not independently executed. The filename audit groups basenames before .rf.: 327 apparent source groups, 143 spanning splits, 95 singletons and 232 triplets. Excluding validation groups leaves 520 images in 226 groups. The presentation's original approximate bootstrap interval was −6.9 to +2.0 points; the checked-in deterministic bootstrap (20,000 replicates, seed 117 reset per subset, sorted groups, explicit LCG) gives −6.83 to +1.94 points for crop minus baseline, and +1.53 to +8.66 points for fallback minus baseline. Small differences in bootstrap endpoints reflect resampling variation; the conclusion is unchanged. Group identity is not verified; no signer/background independence can be claimed; 25% was selected on validation.

The saved failure-case CSV identifies verified validation examples (C11 missed, D24→F, C0→G). The analysis command with `--image-root .` renders a [saved labeled panel](results/failure_examples.png) from those source images. These examples represent the error types shown on slide 7; the original slide thumbnails are retained separately because their exact source identities were not established. Background-specific accuracy was not evaluated; the legacy two-condition table marks those fields N/A. Fresh-clone testing on December 6, 2026 passed package imports, GPU availability, all seven unit tests, the public dataset download (23,325,794 bytes; 791 usable images), both pretrained checkpoint downloads, and the three-image smoke test (identical predictions). All 12 full inference commands completed in a fresh Colab runtime, with outputs saved separately from the original measurements. Running analyze_final.py on these regenerated outputs (including the failure panel) reproduced all reported aggregate counts, matched-subset results, source-group statistics and deterministic bootstrap intervals. This verifies end-to-end execution and the reported aggregate analysis. A subsequent comparison of all 12 regenerated JSON accuracies and per-image CSVs, sorted by image and compared on image, label, predicted, and detection_failed, confirmed exact agreement for every experiment (all accuracies match: True; all predictions match: True). The successful public downloads required no project-specific private files. The team also confirmed logged-out browser verification and testing on a different teammate's machine. See [the recorded reproduction comparison](results/reproduction_comparison.csv), transcribed from the successful Colab comparison output; the complete notebook regenerates that table directly.
