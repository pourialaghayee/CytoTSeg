# ETH-CLL with patient classification

Train a compact U-Net on the public ETH-CLL dataset, then compare its masks with Cellpose on held-out patients. You’ll finish with a trained model, per-cell measurements and a patient classification report.

This is a separate example from the [ICellCNN-SS quick start](quickstart.md). [Install CytoTSeg](installation.md) first. Run the commands from the repository root in your activated environment.

!!! tip "Try the commands without downloading data"
    Preview all nine stages with the example configuration. A dry run prints the commands without loading images, checking the data path or training a model.

    ```bash
    python main.py all --config configs/eth_cll.example.json --dry-run
    ```

## 1. Download the data

Download `ETH_DATA_CytoTseg_Paper.zip` (about 0.1 GB) from [Zenodo](https://doi.org/10.5281/zenodo.20326516) and extract it in your data directory.

```bash
unzip ETH_DATA_CytoTseg_Paper.zip
```

The archive contains **48,769 images** from 10 patients with chronic lymphocytic leukemia (CLL) and 10 controls. All recordings are at **400 Hz**.

??? example "Expected directory structure"

    ```text
    ETH_DATA_CytoTseg_Paper/
    ├── CLL/
    │   ├── CLL_0/
    │   │   ├── MA_Bl1_PBMC_400_rep1/
    │   │   │   └── images/
    │   │   │       ├── frame1.png
    │   │   │       └── ...
    │   │   └── MA_Bl1_PBMC_400_rep2/
    │   └── ...
    └── Control/
        ├── Control_0/
        └── ...
    ```

## 2. Configure the run

Copy the example so you can keep your local paths separate.

```bash
cp configs/eth_cll.example.json configs/eth_cll.local.json
```

In `configs/eth_cll.local.json`, replace the placeholder value for `data.raw_data_root` with the absolute path to the folder containing both `CLL/` and `Control/`. Leave the other data settings unchanged.

```json title="Replacement for the raw_data_root line"
"raw_data_root": "/home/me/data/ETH_DATA_CytoTseg_Paper",
```

Choose the search budget **before** starting. Both options process all the images.

=== "Short test"

    Change these three values in the local configuration. A separate output folder keeps the test model and its search history separate from a full run.

    | Setting | Value |
    | --- | --- |
    | `run.work_dir` | `"../runs/eth_cll_test"` |
    | `training.n_trials` | `5` |
    | `training.epochs` | `10` |

    Use this run to check your setup. A short search can select a different model and yield different scores.

=== "Full search"

    Keep the example settings for a search of 200 trials with up to 100 epochs per trial. Training is the most computationally intensive step. Use a CUDA GPU if available.

    | Setting | Value |
    | --- | --- |
    | `run.work_dir` | `"../runs/eth_cll_400"` |
    | `training.n_trials` | `200` |
    | `training.epochs` | `100` |

## 3. Check the images

Run just the first stage to check the data before starting Cellpose.

```bash
python main.py all --config configs/eth_cll.local.json --to-step prepare
```

With the complete public archive you should see the following counts.

```text
400Hz: patients=20 | total_images=48769
1500Hz: patients=0 | total_images=0
```

An empty 1500 Hz file is expected. If the 400 Hz count is zero, check the [directory layout and recording names](pipeline.md#prepare).

## 4. Run the workflow

```bash
python main.py all --config configs/eth_cll.local.json
```

The pipeline skips the completed preparation stage. It normalizes the images, generates and cleans teacher masks, and splits the data by patient. The default split reserves two patients for training and 18 for testing. After the student search, it evaluates the selected model, measures cell shapes and runs classification.

If the run stops, fix the error and repeat the same command. When changing settings for a new experiment, choose a fresh `run.work_dir`. The pipeline checks for existing files and can reuse results from an older configuration.

## 5. Find the results

Look in `runs/eth_cll_test/` for the short test or `runs/eth_cll_400/` for the full search. The paths below are relative to that directory.

| Result | File or directory |
| --- | --- |
| Selected architecture and threshold | `05_student/config_unet_v2.json` |
| Trained weights | `05_student/checkpoints/best_model.pth` |
| Test scores and speed | `05_student/evaluation_results.json` |
| Images and masks | `06_predictions/test_unet_preds.pkl` |
| Per-cell morphology | `07_morphology/` |
| Patient classification | `08_classification/summary_report.txt` |

[Inspect results :material-arrow-right:](results.md){ .md-button .md-button--primary }
[Segment new images](inference.md){ .md-button }
