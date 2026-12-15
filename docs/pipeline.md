# Pipeline stages

`main.py` runs the stages below in a fixed order. Each stage runs a standalone script. Output paths in the table are relative to `run.work_dir`. Select a stage to see its inputs, settings and behavior.

| Stage | Script | Reads | Writes |
| --- | --- | --- | --- |
| [`prepare`](#prepare) | `Data_preparation.py` | raw PNG folders | `00_prepared/data_400.pkl`, `data_1500.pkl` |
| [`normalize`](#normalize) | `Data_normalization.py` | `00_prepared/data_<f>.pkl` | `01_normalized/data_<f>_normalized.pkl` |
| [`teacher`](#teacher) | `Teacher_inference.py` | normalized pickle | `02_teacher/data_<f>_teacher.pkl` |
| [`clean-teacher`](#clean-teacher) | `Cleaning.py` | teacher pickle | `03_cleaned/data_<f>_teacher_clean.pkl` |
| [`split`](#split) | `Train_test_split.py` | cleaned pickle | `04_split/train.pkl`, `test.pkl` |
| [`train`](#train) | `Unet_train.py` | `train.pkl` | `05_student/` |
| [`evaluate`](#evaluate) | `Unet_eval.py` | `test.pkl` and the student | `06_predictions/test_unet_preds.pkl`, `05_student/evaluation_results.json` |
| [`clean-student`](#clean-student) | `Cleaning_student.py` | predictions | `06_predictions/test_unet_preds_cleaned.pkl` |
| [`morphology`](#morphology) | `Morphology_extraction.py` | predictions | `07_morphology/` |
| [`classify`](#classify) | `Classifier.py` | `07_morphology/test_morphology.pkl` | `08_classification/` |

`<f>` is `data.frequency` (400 or 1500).

Two stages are optional:

- **`clean-student`** runs only when `evaluation.clean_predictions` is `true`.
- **`classify`** runs unless `classification.enabled` is `false`.

## Running the pipeline

For [ICellCNN-SS](quickstart.md), first run the ZIP importer. Then use the following command to skip the ETH-CLL loader and run the seven stages from normalization through morphology.

```bash
python main.py all --config configs/icellcnn.example.json --from-step normalize
```

The table shows the general commands. Replace `C` with your configuration file. Optional stages depend on your settings.

| Command | Stages it runs |
| --- | --- |
| `python main.py all --config C` | all stages |
| `python main.py prepare --config C` | prepare, normalize, teacher, clean-teacher, split |
| `python main.py train --config C` | train |
| `python main.py evaluate --config C` | evaluate, clean-student, morphology, classify |
| `python main.py show-config --config C` | none: prints the configuration and every resolved command |

| Option | Effect |
| --- | --- |
| `--dry-run` | Print the commands without running them. |
| `--from-step NAME` | Start at this stage, within the chosen command. |
| `--to-step NAME` | Stop after this stage, within the chosen command. |
| `--force` | Run stages even when their outputs already exist. |

For example, `python main.py all --config C --from-step evaluate --to-step morphology` runs `evaluate` and `morphology`, with `clean-student` in between if enabled.

**Finished stages are skipped.** A stage is skipped when all of its output files already exist. After an error, fix the cause and run the same command again.

To redo a stage, you have two options:

- delete its output files, or
- use `--force` together with `--from-step` and `--to-step`. `--force` applies to every selected stage, so narrow the selection first.

Each stage runs as a separate process, with the same Python interpreter, from the repository folder.

## prepare

`Data_preparation.py` reads the raw ETH-CLL images.

- **Where it looks.** `data.raw_data_root` must contain a `CLL/` folder, a `Control/` folder, or both. Each sub-folder of these is one patient; its name is the patient ID.
- **What counts as a recording.** Inside a patient folder, any folder that contains an `images/` sub-folder.
    - Its recording frequency, 400 or 1500, is read from the folder's name or its parent's name.
    - The number must stand on its own, as in `MA_Bl1_PBMC_400_rep1`.
- **How images are read.** All `.png` files in `images/` are read as grayscale arrays, in file-name order.
- **What it writes.** One pickle per frequency, both always written: `{patient_id: {"images": [image, ...]}}`.

The [ICellCNN-SS importer](quickstart.md#2-prepare-the-sample) replaces this stage for that ZIP archive. For other layouts, see [Train on your data](own-data.md).

## normalize

`Data_normalization.py` normalizes every image:

1. It converts the image to grayscale.
2. It optionally applies CLAHE contrast enhancement (`normalization.clahe`).
3. It clips the image at its own `percentile_low` and `percentile_high` percentiles (1 and 99 by default) and scales it to 0–1.

- **`tile_size`.** At `0` (the default), the whole image is used for the percentiles. With a positive value, percentiles are computed per tile; that only helps with uneven illumination.
- **Output.** The normalized images go under the key `normalized_images`. Settings and timing go under `normalization_info`.
- **Speed.** `normalization.workers` sets how many threads are used.

## teacher

`Teacher_inference.py` runs a Cellpose model on `normalized_images` and adds instance masks (0 for background, 1…N for cells) under `teacher.output_key`.

- **`teacher.model`.** `cyto2`, or the path to a trained Cellpose model file.
- **`teacher.diameter`.** The expected cell diameter in pixels. If you leave it out, Cellpose estimates it.
- **Cellpose thresholds.** `teacher.flow_threshold` and `teacher.cellprob_threshold` are Cellpose's own.
- **`teacher.disable_internal_normalization: true`.** Switches off Cellpose's own normalization; the images are already normalized.
- **`teacher.chunk_size`.** How many images go to Cellpose at once.
- **GPU.** Used unless `run.device` is `cpu`.

## clean-teacher

`Cleaning.py` removes implausible objects from every teacher mask, then numbers the remaining cells 1…M again. The results go under `teacher.clean_key`.

For each object, with contour area *A* and perimeter *P* in pixels, it computes:

- the area (number of pixels)
- circularity = 4π*A*/*P*²
- deformation = 1 − 2√(π*A*)/*P*
- aspect ratio = major / minor axis of a fitted ellipse (for very small contours, of the minimum-area rectangle)

An object is removed if it breaks any limit of the preset chosen with `data.dataset`:

| Preset | Min. area (px) | Min. circularity | Max. aspect ratio | Max. deformation | Border filter |
| --- | --- | --- | --- | --- | --- |
| `eth400` | 75 | 0.60 | 4.0 | 0.40 | yes |
| `eth1500` | 75 | 0.60 | 4.0 | 0.40 | yes |
| `guck2022` | 160 | 0.80 | 5.0 | 0.45 | no |
| `guck2025` | 150 | 0.25 | 12.0 | 0.60 | no |
| `icellcnn` | 2500 | 0.85 | 4.0 | 0.40 | no |

The border filter removes two kinds of object (a 2-pixel margin counts as touching a border):

- objects covering at least 25% of the image that touch two or more image borders
- wide bands that touch a border, span at least 70% of the image width, and are at least 6 times wider than high

For a new kind of image, check these limits first; see [Your own data](own-data.md#4-choose-or-add-a-cleaning-preset).

## split

`Train_test_split.py` splits the data by patient.

- **Which patients take part.** Only patients whose ID starts with `CLL_` or `Control_`, and both groups must be present.
- **Who trains.** Patients are sorted by number of images. Ties follow sorted patient IDs. The ICellCNN-SS example maps SS to `CLL_` and HD to `Control_` for compatibility with the split.
    - With `split.single_patient_train: true` (the default), the largest `CLL_` patient and the largest `Control_` patient form the training set. All other patients form the test set.
    - With `false`, the largest *k* patients of each group form the training set. Here *k* = max(1, floor((1 − `test_ratio`) × *n*)), and *n* is the size of the smaller group.
- **Masks.** They are converted to binary (cell or background).
- **`train.pkl`** has one entry per image.
- **`test.pkl`** is grouped by patient, with the keys `image` and `Ground_truth`.
- **Also written:** `train_patients.txt`, `test_patients.txt`, `config.json`, `run_stats.json` and `run_log.txt`.

## train

`Unet_train.py` runs the student search and trains the final student, as described in [How it works](how-it-works.md#the-student-search).

The `training.*` settings that matter most:

- **`n_trials`**: the total number of completed candidates.
    - It counts across runs. If the study already has 120 completed trials and `n_trials` is 200, only 80 more run.
    - To extend a completed search, raise `n_trials` and run `python main.py train --config configs/eth_cll.local.json --force`. This reuses the saved study and retrains the final student. Refresh dependent results with `python main.py evaluate --config configs/eth_cll.local.json --force`.
- **`epochs`** and **`early_stop_patience`**: limit how long each candidate trains.
- **`dice_threshold`** (0.95): the share of the best Dice that the chosen student must reach.
- **`validation_fraction`** (0.15): the share of training images kept for validation.
- **`seed`** (333): the random seed.

Outputs: see [Outputs](outputs.md#05_student).

## evaluate

`Unet_eval.py` loads the chosen student from `05_student/` (`config_unet_v2.json` and `checkpoints/best_model.pth`) and segments every test image.

- **Batching.** Images go in batches of `evaluation.batch_size`. Images in a batch are padded to the same size using `evaluation.pad_mode`.
- **Masks.** Probabilities are cut at the calibrated threshold. The masks (0 or 255) are stored under `Unet_preds`.
- **Metrics.** For each image, Dice, IoU, precision and recall are computed against `Ground_truth`, which is the cleaned teacher mask.
- **Files.** It writes `05_student/evaluation_results.json`, with per-patient and overall results, and `06_predictions/inference_stats.tsv`, with run time per patient.

## clean-student

Optional (`evaluation.clean_predictions: true`).

`Cleaning_student.py` applies the same limits as `clean-teacher` to the student masks. Separate cells are first labeled as connected regions. In addition:

- **`eth400` and `eth1500`:** the same border filter as above.
- **`guck2022` and `guck2025`:** a dark-zone filter removes objects whose bounding box reaches into the top 14 rows (rows 0–13) or into row 65 and below.

The cleaned masks replace `Unet_preds` in a separate file, `test_unet_preds_cleaned.pkl`, which `morphology` then uses.

## morphology

`Morphology_extraction.py` splits each mask into single objects and computes 19 contour features for every object. It does this for each mask set in `morphology.model_keys`; by default `Ground_truth` (the teacher) and `Unet_preds` (the student).

In the table, *A* is the contour area and *P* the perimeter, both in pixels:

| Feature | Definition |
| --- | --- |
| `Area` | *A* × `area_scale` |
| `HullArea` | convex hull area × `area_scale` |
| `Perimeter_px`, `HullPerimeter_px` | length of the contour and of its convex hull, in pixels |
| `Length_px`, `Height_px` | longer and shorter side of the upright bounding box |
| `AspectRatio` | `Length_px` / `Height_px` |
| `Deformation` | 1 − 2√(π*A*)/*P* |
| `Circularity` | 4π*A*/*P*² |
| `Solidity` | *A* / hull area |
| `Porosity` | hull area / *A* |
| `Convexity` | hull perimeter / *P* |
| `Extent` | *A* / bounding-box area |
| `EquivalentDiameter` | √(4 × `Area` / π), so it follows `area_scale` |
| `InertiaRatio` | major / minor axis of a fitted ellipse (from image moments for very small contours) |
| `Eccentricity` | eccentricity of the fitted ellipse |
| `Orientation_deg` | angle of the fitted ellipse |
| `FeretMax_px`, `FeretMin_px` | sides of the minimum-area rotated rectangle |

### Area calibration

The ICellCNN-SS example sets `morphology.area_scale` to `1.0` so measurements stay in image units. Read `Area` and `HullArea` as square pixels and `EquivalentDiameter` as pixels. Built-in area plots assume µm², so leave `save_plots` off until you have a physical calibration.

ETH-CLL uses **0.5 µm per pixel** along both axes. With square pixels, set `morphology.area_scale` to the pixel spacing squared. The default is therefore 0.5² = **0.25 µm² per pixel²**.

For example, a contour covering 100 pixel² has an `Area` of 25 µm² and an `EquivalentDiameter` of about 5.64 µm. `HullArea` uses the same area scale. Features ending in `_px` stay in pixels, and dimensionless ratios such as circularity are unchanged.

For another instrument, use its calibrated pixel spacing. A single scale cannot correct unequal horizontal and vertical spacing for all shape measurements.

## classify

The ICellCNN-SS quick start disables this stage. The [ETH-CLL tutorial](eth-cll.md) includes it.

`Classifier.py` takes the per-cell features of one mask set (`classification.selected_model`, by default `Unet_preds`) and works per patient:

1. **Features.** It summarizes them per patient (mean, median, standard deviation, coefficient of variation).
2. **Labels.** Patients whose ID starts with `CLL` are the positive class; all others are the negative class.
3. **Validation.** It runs nested cross-validation for a random forest, an SVM and a logistic regression, as described in [How it works](how-it-works.md#downstream-classification).

Each group needs enough patients for the folds:

- at least `outer_folds` patients per group
- enough patients left in each training part for `inner_folds`
