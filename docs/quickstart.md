# Quick start with ICellCNN-SS

Train a small U-Net to segment T cells in bright-field images from [ICellCNN-SS](datasets.md). You’ll compare its masks with Cellpose on seven held-out donors and measure cell shape.

[Install CytoTSeg](installation.md) first. Run the commands below from the repository root in your activated Python environment. The example configuration is ready to use.

## 1. Download the images

Download **ImageFlowCytometryTcellData.zip** (2.2 GB) from [Zenodo record 5391155](https://zenodo.org/records/5391155). Leave the ZIP intact. The example reads it directly.

[Download the ZIP :material-download:](https://zenodo.org/records/5391155/files/ImageFlowCytometryTcellData.zip?download=1){ .md-button .md-button--primary }

The archive contains 89,375 images from five people with Sézary syndrome (`SS1`–`SS5`) and four healthy donors (`HD1`–`HD4`). The tutorial uses **64 images per donor** for a total of 576 images.

## 2. Prepare the sample

If you saved the ZIP elsewhere, replace the path below with its location.

```bash
python examples/prepare_icellcnn.py ~/Downloads/ImageFlowCytometryTcellData.zip
```

Look for this message before you continue.

```text
Prepared 576 images from 9 donors in runs/icellcnn/00_prepared/data_400.pkl
```

The example samples images with a fixed seed across each donor’s recording folders. It stores the original ZIP paths in `source_files` alongside the grayscale images.

??? info "Why do the files say 400 and CLL?"
    CytoTSeg uses `400` as a filename convention for this import. It says nothing about the acquisition rate. The split script also expects two group prefixes. The example retains each donor ID, adding `CLL_` for SS and `Control_` for HD. For example, `CLL_SS1` refers to donor SS1 with Sézary syndrome. The prefix is a software convention and carries no diagnosis.

## 3. Check the pipeline

The ZIP importer has already prepared the images. **Start at `normalize`** to skip the ETH-CLL folder reader. A dry run prints the seven selected stages without running the models.

```bash
python main.py all --config configs/icellcnn.example.json --from-step normalize --dry-run
```

```text
Selected stages: normalize -> teacher -> clean-teacher -> split -> train -> evaluate -> morphology
```

## 4. Train and evaluate

```bash
python main.py all --config configs/icellcnn.example.json --from-step normalize
```

Cellpose Cyto2 generates masks using a 73-pixel diameter. The `icellcnn` [cleaning preset](pipeline.md#clean-teacher) removes implausible objects. CytoTSeg keeps all images from each donor together.

| Split | Donors | Images |
| --- | --- | ---: |
| Training and validation | SS1 and HD1 | 128 |
| Test | SS2–SS5 and HD2–HD4 | 448 |

The [example configuration](configuration.md) tries two student architectures for up to 20 epochs each and retrains the selected model. This short run demonstrates segmentation and morphology. It skips patient classification and uses a smaller search than the [study benchmarks](benchmarks.md).

If the run stops, fix the error and repeat the command in this step. Completed stages are skipped. You only need to prepare the ZIP once.

## 5. Inspect the results

Open `runs/icellcnn/05_student/evaluation_results.json`. Check that `overall.n_patients` is **7** and `overall.n_images_total` is **448**. The Dice score measures agreement with the cleaned teacher masks. Inspect the predictions before interpreting cell measurements. In this short run, small mask fragments can inflate the object count.

| Under `runs/icellcnn/` | What you’ll find |
| --- | --- |
| `04_split/train_patients.txt` and `test_patients.txt` | Donor IDs in each split |
| `05_student/checkpoints/best_model.pth` | Trained student weights |
| `06_predictions/test_unet_preds.pkl` | Test images, teacher masks and student predictions |
| `07_morphology/` | Cell measurements, with areas in square pixels |

[Inspect results :material-arrow-right:](results.md){ .md-button .md-button--primary }
[Segment new images](inference.md){ .md-button }

## Try a larger sample

Copy `configs/icellcnn.example.json` to `configs/icellcnn.local.json` and set `run.work_dir` to `"../runs/icellcnn_large"`. Use the same new directory for the importer to keep your original results separate.

```bash
python examples/prepare_icellcnn.py ~/Downloads/ImageFlowCytometryTcellData.zip --per-donor 128 --work-dir runs/icellcnn_large
python main.py all --config configs/icellcnn.local.json --from-step normalize
```

For a complete example with patient classification, follow the [ETH-CLL tutorial](eth-cll.md).
