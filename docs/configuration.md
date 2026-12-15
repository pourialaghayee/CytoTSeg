# Configuration

`main.py` reads one JSON file. Choose an example to match your data.

| Example | Configuration | Starting point |
| --- | --- | --- |
| [ICellCNN-SS quick start](quickstart.md) | [`configs/icellcnn.example.json`](https://github.com/pourialaghayee/CytoTSeg/blob/master/configs/icellcnn.example.json) | Import the ZIP, then start at `normalize`. |
| [ETH-CLL with classification](eth-cll.md) | [`configs/eth_cll.example.json`](https://github.com/pourialaghayee/CytoTSeg/blob/master/configs/eth_cll.example.json) | Set the extracted data path and start at `prepare`. |

Preview the ICellCNN-SS commands without running the models.

```bash
python main.py all --config configs/icellcnn.example.json --from-step normalize --dry-run
```

The two required keys are `data.raw_data_root` and `run.work_dir`. The ZIP importer takes the archive path on the command line, so the ICellCNN-SS run skips the stage that reads `raw_data_root`. Keep `frequency` at `400` to match the imported filename.

The tables below show defaults for omitted keys. The ICellCNN-SS example sets the teacher diameter to 73 pixels, limits the search to two trials of up to 20 epochs, uses square pixels for area and disables classification. ETH-CLL uses a 13.5-pixel diameter. Both examples keep Cellpose’s internal normalization enabled.

!!! tip "Relative paths"
    The pipeline resolves relative paths from the configuration file’s directory. For example, `../runs/icellcnn` in `configs/icellcnn.example.json` points to `CytoTSeg/runs/icellcnn/`.

## data

| Key | Default | Meaning |
| --- | --- | --- |
| `raw_data_root` | *required* | Folder with the raw images, containing `CLL/` and/or `Control/`. It is only read by the `prepare` stage. |
| `frequency` | `400` | Which recordings to process: `400` or `1500`. It also sets the file names (`data_400.pkl`, …). |
| `dataset` | `eth<frequency>` | Cleaning preset: `eth400`, `eth1500`, `guck2022`, `guck2025` or `icellcnn`. See [clean-teacher](pipeline.md#clean-teacher). |
| `image_key` | `normalized_images` | Which images the teacher and the split use. |

## run

| Key | Default | Meaning |
| --- | --- | --- |
| `work_dir` | *required* | Folder for all outputs of this run. |
| `device` | `auto` | `auto` (GPU if available), `cuda` or `cpu`. |

## normalization

| Key | Default | Meaning |
| --- | --- | --- |
| `percentile_low` | `1.0` | Lower clipping percentile of each image. |
| `percentile_high` | `99.0` | Upper clipping percentile of each image. |
| `tile_size` | `0` | `0` uses the whole image; a positive value uses tiles of this size (for uneven illumination only). |
| `output_dtype` | `float32` | `float32` (values 0–1) or `uint8` (values 0–255). |
| `workers` | `8` | Number of threads. |
| `clahe` | `false` | Apply CLAHE contrast enhancement before normalization. |

## teacher

| Key | Default | Meaning |
| --- | --- | --- |
| `model` | `cyto2` | Cellpose model name, or the path to a trained Cellpose model file. |
| `diameter` | not set | Expected cell diameter in pixels. If not set, Cellpose estimates it. The examples use `73` for ICellCNN-SS and `13.5` for ETH-CLL. |
| `chunk_size` | `256` | Number of images passed to Cellpose at once. |
| `flow_threshold` | `0.4` | Cellpose flow-error threshold. |
| `cellprob_threshold` | `0.0` | Cellpose cell-probability threshold. |
| `disable_internal_normalization` | `false` | `true` switches off Cellpose's own normalization; the images are already normalized. |
| `output_key` | `cyto2_finetuned` | Key under which the teacher masks are stored. The name is kept for compatibility, even for a model that is not fine-tuned. |
| `clean_key` | `cyto2_finetuned_clean` | Key under which the cleaned teacher masks are stored. |

## split

| Key | Default | Meaning |
| --- | --- | --- |
| `single_patient_train` | `true` | `true`: train on the largest `CLL_` and the largest `Control_` patient. `false`: use `test_ratio`. |
| `test_ratio` | `0.95` | Used only when `single_patient_train` is `false`. The largest max(1, floor((1 − `test_ratio`) × *n*)) patients of each group are used for training; *n* is the size of the smaller group. |
| `random_seed` | `42` | Seed passed to the split script. The current split rules (largest patients first) are deterministic. |

## training

| Key | Default | Meaning |
| --- | --- | --- |
| `seed` | `333` | Random seed for the search and the final training. |
| `validation_fraction` | `0.15` | Share of training images kept for validation. |
| `n_trials` | `200` | Total number of completed candidates in the search, counted across runs. |
| `epochs` | `100` | Maximum epochs per candidate and for the final student. |
| `early_stop_patience` | `15` | Epochs without a better validation Dice before training stops. |
| `dice_threshold` | `0.95` | The chosen student must reach this share of the best Dice on the Pareto front. |
| `disable_amp` | `false` | `true` switches off mixed precision on the GPU. |

## evaluation

| Key | Default | Meaning |
| --- | --- | --- |
| `batch_size` | `32` | Images per inference batch. |
| `pad_mode` | `reflect` | How images in a batch are padded to the same size: `reflect`, `edge` or `constant`. |
| `clean_predictions` | `false` | `true` adds the [clean-student](pipeline.md#clean-student) stage. |

## morphology

| Key | Default | Meaning |
| --- | --- | --- |
| `area_scale` | `0.25` | ICellCNN-SS uses `1.0` for areas in square pixels. ETH-CLL uses 0.5 µm/px, so `Area` and `HullArea` are in µm² and `EquivalentDiameter` is in µm. See [area calibration](pipeline.md#area-calibration). |
| `model_keys` | `["Ground_truth", "Unet_preds"]` | Mask sets to measure: `Ground_truth` (cleaned teacher masks) and `Unet_preds` (student masks). |
| `save_plots` | `false` | `true` also saves feature plots per patient and per group. |

## classification

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `true` | `false` skips the `classify` stage. |
| `selected_model` | `Unet_preds` | Which mask set's features to classify: `Unet_preds` (student) or `Ground_truth` (teacher). |
| `random_state` | `42` | Random seed for the cross-validation and the models. |
| `outer_folds` | `3` | Outer folds of the nested cross-validation (at least 2). |
| `inner_folds` | `2` | Inner folds of the nested cross-validation (at least 2). |
| `k_values` | `[5, 10, 20, "all"]` | Numbers of features to try in the inner loop; `"all"` keeps every feature. |
