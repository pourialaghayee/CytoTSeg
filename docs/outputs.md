# Outputs

A complete run writes numbered folders inside `run.work_dir`. Use the [results tutorial](results.md) to load the report, display masks and check cell measurements. The [ICellCNN-SS quick start](quickstart.md) writes to `runs/icellcnn/`. It uses `400` as a filename label, creates only `data_400.pkl` in `00_prepared/` and finishes at `07_morphology/`. The `source_files` list in the prepared pickle maps each image index back to the original ZIP entry.

The tree below shows the [ETH-CLL example](eth-cll.md) with classification enabled. Here `<f>` stands for the recording frequency (400 or 1500).

```text
runs/eth_cll_400/
├── 00_prepared/        data_400.pkl, data_1500.pkl
├── 01_normalized/      data_<f>_normalized.pkl
├── 02_teacher/         data_<f>_teacher.pkl
├── 03_cleaned/         data_<f>_teacher_clean.pkl
├── 04_split/           train.pkl, test.pkl, patient lists, logs
├── 05_student/         search results, selected student, evaluation
├── 06_predictions/     test_unet_preds.pkl, inference_stats.tsv
├── 07_morphology/      feature tables per patient, test_morphology.pkl
└── 08_classification/  cross-validation results, final classifiers
```

!!! warning "Pickle files"
    Python pickle files can run code when they are loaded. Only load pickles, datasets and checkpoints from sources you trust.

## 00_prepared to 03_cleaned

For ETH-CLL, the preparation stage writes one pickle per frequency. The next three stages each write a pickle for the selected frequency. Each file contains a dictionary grouped by patient.

| Key | Added by | Content |
| --- | --- | --- |
| `images` | `prepare` | raw grayscale images |
| `normalized_images` | `normalize` | images scaled to 0–1 |
| `normalization_info` | `normalize` | normalization settings and timing |
| `cyto2_finetuned` | `teacher` | teacher instance masks (0 = background, 1…N = cells) |
| `cyto2_finetuned_clean` | `clean-teacher` | cleaned teacher masks |

The two mask keys follow `teacher.output_key` and `teacher.clean_key`.

## 04_split

| File | Content |
| --- | --- |
| `train.pkl` | One entry per training image, with `image`, `Ground_truth` (binary cleaned teacher mask), `pid` and `img_index`. |
| `test.pkl` | One entry per test patient, with the lists `image` and `Ground_truth`. |
| `train_patients.txt`, `test_patients.txt` | Patient IDs in each set. |
| `config.json`, `run_stats.json`, `run_log.txt` | Split settings, counts and a readable log. |

## 05_student

| File | Content |
| --- | --- |
| `config_unet_v2.json` | The selected student and how to use it. It holds the architecture (depth, base channels, parameters), training settings, the calibrated threshold, the validation Dice, the inference time per image, and the chosen Optuna trial. |
| `checkpoints/best_model.pth` | Weights of the final student. |
| `checkpoints/trial_NNNN.pth` | Weights of every candidate from the search. |
| `optuna_study.db` | The complete search (SQLite). Running again continues it. |
| `optuna_trials.csv` | One row per candidate: Dice, parameters, whether it is on the Pareto front, and its settings. Use it for your own plots. |
| `final_summary.txt` | Readable summary of the search and the selection. |
| `optuna_plots/` | Pareto front, search history, parameter importance and other diagnostics. |
| `plots/final_training_curves.png` | Loss, Dice, IoU and learning rate of the final training. |
| `logs/optuna_log_*.txt` | Full log of each training run. |
| `evaluation_results.json` | Written by `evaluate`: overall Dice, IoU and throughput, plus per-patient Dice, IoU, precision, recall and timing. |

!!! note
    Dice and IoU in `evaluation_results.json` compare the student with the cleaned **teacher** masks.

## 06_predictions

| File | Content |
| --- | --- |
| `test_unet_preds.pkl` | `test.pkl` plus the student masks under `Unet_preds`, one binary mask (0 or 255) per image. |
| `inference_stats.tsv` | Number of images and run time per patient, plus totals. |
| `test_unet_preds_cleaned.pkl` | Only with `evaluation.clean_predictions: true`: cleaned student masks. |

## 07_morphology

| File | Content |
| --- | --- |
| `<patient>_<mask set>_morphology.csv` | One row per cell with the [19 features](pipeline.md#morphology), for each patient and each mask set (`Ground_truth`, `Unet_preds`). |
| `test_morphology.pkl` | The predictions pickle plus the feature tables, under `Ground_truth_morphology` and `Unet_preds_morphology`. |
| `cell_stats.tsv`, `coverage_summary.csv` | Number of images and objects per patient and mask set. |
| `morphology_results.txt` | Readable report of the stage. |
| `plots/` | Only with `morphology.save_plots: true`: feature plots per patient (`per_patient/`) and per group (`group_level/`). |

Every row of a feature table also has `Mask_ID`, `Patient_ID`, `Group` (`CLL` or `Control`), `SourceModel`, `SourceImageIdx` and `OriginalLabel`.

## 08_classification

This directory is created only when `classification.enabled` is true.

| File | Content |
| --- | --- |
| `summary_report.txt` | Readable summary: data, settings, results of each classifier, and the best model. |
| `nested_cv_performance_summary.csv` | Cross-validated metrics of each classifier. |
| `nested_cv_k_selection.csv` | For each classifier and outer fold: the number of features chosen, and the fold's accuracy, AUC and F1. |
| `feature_frequency_<model>.csv` / `.png` | How often each feature was selected. |
| `nested_cv_<model>.png`, `model_comparison.png`, `confusion_matrix_best_model.png` | Result plots. |
| `final_model_<model>.pkl` | Each classifier refit on all patients, using the features selected most often across the outer folds. |
| `nested_cv_complete_results.pkl` | All results in one file. |
| `prediction_speed_comparison.csv` | Training and prediction time of each final classifier. |
