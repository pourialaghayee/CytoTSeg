# Command-line reference

Every stage is a standalone script, so you can run it without `main.py`. This page lists the options of each script, written from the scripts' argument definitions. Run `python <script>.py --help` to see the options of the version you have installed.

For a first run, follow the [ICellCNN-SS quick start](quickstart.md). For settings shared across multiple stages, use the [configuration reference](configuration.md).

## main.py

Runs the workflow, or one section of it, from a JSON configuration.

```bash
python main.py {all,prepare,train,evaluate,show-config} --config CONFIG [options]
```

| Option | Default | Description |
| --- | --- | --- |
| `command` | *required* | `all`, `prepare`, `train`, `evaluate` or `show-config`; see [Pipeline stages](pipeline.md#running-the-pipeline). |
| `--config` | *required* | Pipeline JSON configuration. |
| `--dry-run` | off | Print the commands without running them. |
| `--force` | off | Run stages even when their outputs exist. |
| `--from-step` | — | Start at this stage, within the chosen command. |
| `--to-step` | — | Stop after this stage, within the chosen command. |

## Data_preparation.py

Collects the ETH-CLL PNG images into one 400 Hz and one 1500 Hz pickle.

| Option | Default | Description |
| --- | --- | --- |
| `--data-root` | *required* | Folder containing the `CLL/` and `Control/` patient folders. |
| `--output-dir` | *required* | Folder for the two pickle files. |
| `--output-400` | `data_400.pkl` | File name of the 400 Hz pickle. |
| `--output-1500` | `data_1500.pkl` | File name of the 1500 Hz pickle. |
| `--store-paths` | off | Store image paths instead of image arrays. Useful for checking the folder layout; later stages need arrays. |

## Data_normalization.py

Normalizes every image of a patient pickle and adds `normalized_images`.

| Option | Default | Description |
| --- | --- | --- |
| `--input` | *required* | Input patient pickle. |
| `--output` | *required* | Output pickle. |
| `--clahe` | off | Apply CLAHE before normalization. |
| `--percentile-low` | `1.0` | Lower clipping percentile. |
| `--percentile-high` | `99.0` | Upper clipping percentile. |
| `--tile-size` | `0` | `0` uses the whole image; a positive value uses tiles of this size. |
| `--output-dtype` | `float32` | `float32` or `uint8`. |
| `--workers` | number of CPUs, at most 16 | Number of threads. |
| `--progress-every` | `5` | Print progress every N patients. |

## Teacher_inference.py

Adds Cellpose instance masks (pseudo-labels) to a patient pickle.

| Option | Default | Description |
| --- | --- | --- |
| `--input` | *required* | Normalized patient pickle. |
| `--output` | *required* | Output pickle with the teacher masks added. |
| `--image-key` | `normalized_images` | Images to segment. |
| `--output-key` | `cyto2_finetuned` | Key for the masks. |
| `--model` | `cyto2` | Cellpose model name or trained model path. |
| `--diameter` | — | Expected cell diameter in pixels; leave out for automatic estimation. |
| `--chunk-size` | `256` | Images per Cellpose call. |
| `--flow-threshold` | `0.4` | Cellpose flow-error threshold. |
| `--cellprob-threshold` | `0.0` | Cellpose cell-probability threshold. |
| `--cpu` | off | Do not use the GPU. |
| `--no-cellpose-normalize` | off | Switch off Cellpose's internal normalization. |

## Cleaning.py

Removes implausible objects from teacher masks, using a dataset preset.

| Option | Default | Description |
| --- | --- | --- |
| `--input` | *required* | Input patient pickle. |
| `--output` | *required* | Output pickle. |
| `--dataset` | *required* | Preset: `eth400`, `eth1500`, `guck2022`, `guck2025` or `icellcnn`. |
| `--input-key` | `cyto2_finetuned` | Masks to clean. |
| `--output-key` | `cyto2_finetuned_clean` | Key for the cleaned masks. |
| `--progress-every` | `100` | Print progress every N images. |

## Train_test_split.py

Creates patient-separated training and test pickles.

| Option | Default | Description |
| --- | --- | --- |
| `--input` | *required* | Cleaned patient pickle. |
| `--output-dir` | *required* | Output folder. |
| `--train-output` | `train.pkl` | File name of the training pickle. |
| `--test-output` | `test.pkl` | File name of the test pickle. |
| `--image-key` | `normalized_images` | Images to use. |
| `--mask-key` | `cyto2_finetuned_clean` | Masks to use. |
| `--random-seed` | `42` | Random seed. |
| `--test-ratio` | `0.95` | Used with `--ratio-split`. |
| `--single-patient-train` | on | Train on the largest patient of each group (the default). |
| `--ratio-split` | off | Use `--test-ratio` instead. |
| `--cll-prefix` | `CLL_` | Patient-ID prefix of the first group. |
| `--control-prefix` | `Control_` | Patient-ID prefix of the second group. |

`main.py` always uses the default prefixes. To use other prefixes, run this script directly.

## Unet_train.py

Searches for a compact U-Net and trains the selected student.

| Option | Default | Description |
| --- | --- | --- |
| `--input` | *required* | Training pickle (`train.pkl`). |
| `--work-dir` | *required* | Output folder. |
| `--device` | `auto` | `auto`, `cpu` or `cuda`. |
| `--seed` | `333` | Random seed. |
| `--validation-fraction` | `0.15` | Share of images kept for validation. |
| `--n-trials` | `200` | Total completed candidates, counted across runs. |
| `--epochs` | `100` | Maximum epochs per candidate. |
| `--early-stop-patience` | `15` | Epochs without improvement before stopping. |
| `--dice-threshold` | `0.95` | Share of the best Dice the chosen student must reach. |
| `--no-amp` | off | Switch off mixed precision. |

## Unet_eval.py

Runs a trained student on a patient-grouped pickle. If ground-truth masks are present, it also computes Dice, IoU, precision and recall.

| Option | Default | Description |
| --- | --- | --- |
| `--work-dir` | *required* | Student folder with `config_unet_v2.json` and `checkpoints/best_model.pth`. |
| `--test-pkl` | *required* | Patient-grouped pickle; images under `image` (or `images`). |
| `--output-pkl` | *required* | Output pickle with the predictions under `Unet_preds`. |
| `--stats-txt` | `inference_stats.tsv` next to `--output-pkl` | Run time per patient. |
| `--batch-size` | `32` | Images per batch. |
| `--pad-mode` | `reflect` | `reflect`, `edge` or `constant`. |
| `--device` | `auto` | `auto`, `cpu` or `cuda`. |

!!! warning
    `Unet_eval.py` always writes `evaluation_results.json` into `--work-dir` and replaces any earlier file there.

## Cleaning_student.py

Removes implausible objects from student masks.

| Option | Default | Description |
| --- | --- | --- |
| `--input` | *required* | Prediction pickle. |
| `--output` | `<input>_cleaned.pkl` | Output pickle. |
| `--in-place` | off | Overwrite the input pickle instead. |
| `--dataset` | *required* | Preset: `eth400`, `eth1500`, `guck2022`, `guck2025` or `icellcnn`. |
| `--input-key` | `Unet_preds` | Masks to clean. |
| `--progress-every` | `100` | Print progress every N images. |

## Morphology_extraction.py

Measures contour features of every object in the masks.

| Option | Default | Description |
| --- | --- | --- |
| `--input` | *required* | Prediction pickle. |
| `--output-dir` | *required* | Output folder. |
| `--final-db` | `<output-dir>/test_morphology.pkl` | Output pickle with the feature tables. |
| `--cell-stats` | `<output-dir>/cell_stats.tsv` | Per-patient object counts. |
| `--area-scale` | `0.25` | Squared pixel spacing in µm²/px² for [calibrated areas](pipeline.md#area-calibration). |
| `--model-keys` | `Ground_truth Unet_preds` | Mask sets to measure. |
| `--save-plots` | off | Also save feature plots. |

## Classifier.py

Runs the nested cross-validation on patient-level morphology features.

| Option | Default | Description |
| --- | --- | --- |
| `--input` | *required* | Morphology pickle (`test_morphology.pkl`). |
| `--output-dir` | *required* | Output folder. |
| `--selected-model` | `Unet_preds` | Mask set whose features are used. |
| `--random-state` | `42` | Random seed. |
| `--outer-folds` | `3` | Outer folds (at least 2). |
| `--inner-folds` | `2` | Inner folds (at least 2). |
| `--k-values` | `5 10 20 all` | Numbers of features to try; `all` keeps every feature. |

## Fine_tune_cellpose.py

Fine-tunes a Cellpose teacher on annotated images; see [Your own data](own-data.md#fine-tune-the-teacher).

| Option | Default | Description |
| --- | --- | --- |
| `--input` | *required* | Annotated pickle: `db[dataset]["image"]` and `db[dataset]["GT"]`. |
| `--output-dir` | *required* | Output folder. |
| `--pretrained-model` | `cyto2` | Starting model: a Cellpose model name or a model file. |
| `--datasets` | all | Dataset keys to use. |
| `--model-name` | generated | Name of the fine-tuned model. |
| `--epochs` | `100` | Training epochs. |
| `--learning-rate` | `1e-05` | Learning rate. |
| `--validation-fraction` | `0.1` | Share of images kept for validation. |
| `--seed` | `0` | Random seed. |
| `--cpu` | off | Do not use the GPU. |
