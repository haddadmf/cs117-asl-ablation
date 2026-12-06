# Contributions — Team 3

Based on the submitted check-in and actual commits. The planned margin assignments changed; the commits below record completed runs.

## Matthew Haddad
- Added the ASL experiment: classifier integration, crop/evaluation/metrics pipeline, dataset preparation, Colab notebook and tests, with ChatGPT code assistance; [c11a704](https://github.com/haddadmf/cs117-asl-ablation/commit/c11a704f35185b9e66862ee8ed9f3e1f2e8c2d50).
- Located the public dataset and ran baseline and 25% validation crop: [ebd1e36](https://github.com/haddadmf/cs117-asl-ablation/commit/ebd1e36b842f74e5dce59dc2a31ad63842995908), [c7ef1fc](https://github.com/haddadmf/cs117-asl-ablation/commit/c7ef1fc0638e347995c32f675ffe6c4b4ed868b4); results/baseline_val.json and results/crop_val.json.
- Ran expanded baseline and 25% crop inference on train/test in Colab, exported measured JSON/CSV and used ChatGPT assistance to import, analyze and document outputs and organize submission.
- Presentation: slides 6–7 (expanded results and failure analysis).
- Cleaned up repository and prepared for final code submission; ran fresh-clone Colab verification of all 12 experiments, including exact prediction comparison.

## Dommenick Lacuata
- Ran 10% validation crop and investigated letter-level results as described in the check-in; [fd45d56](https://github.com/haddadmf/cs117-asl-ablation/commit/fd45d5660e92a550011363326c7730ade021902b).
- Added 30% and 50% validation runs; [d23548f](https://github.com/haddadmf/cs117-asl-ablation/commit/d23548fe1be19ff31cb5835b89dfa71b6ed5ee91). Results: results/crop_margin_010_val.json, crop_margin_030_val.json, crop_margin_050_val.json and prediction CSVs.
- Presentation: slides 4–5 (what we did and results).
- Recorded and narrated the final video presentation.

## William Chen
- Ran 40% crop and investigated detector failures as described in check-in; [b22113b](https://github.com/haddadmf/cs117-asl-ablation/commit/b22113be703147748fd1d3170d3ebc5d94f21f6f).
- Added 0% and 20% validation runs; [331c09c](https://github.com/haddadmf/cs117-asl-ablation/commit/331c09c11425f58f015add529c02406063e04c3d). Results: results/crop_margin_000_val.json, crop_margin_020_val.json, crop_margin_040_val.json and prediction CSVs.
- Presentation: slides 1–3 (introduction, question, data and baseline).
- Recorded and narrated the final video presentation.

## AI assistance
ChatGPT helped with planning, dataset research, substantial code scaffolding and functions in the experiment scripts, source modules, tests, notebook, analysis and documentation. The root README identifies the assisted files. Team executed inference in Colab, analyzed results, supplied measured outputs, and prepared the presentation.
