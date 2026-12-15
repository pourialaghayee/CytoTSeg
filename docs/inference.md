# Segment new images

Use a trained student to generate binary masks without running the teacher, training a new model or providing reference masks.

You need a student from a [completed training run](quickstart.md) and a [patient pickle](own-data.md#1-build-a-patient-pickle) named `new_images.pkl`. The commands below use the ICellCNN-SS student and a fresh directory, `runs/inference/`. Run them from the repository root.

For an ETH-CLL student, replace `runs/icellcnn/` with the directory from your [ETH-CLL run](eth-cll.md) and use `--area-scale 0.25` for images with the same ETH-CLL calibration.

## 1. Set up a separate inference directory

`Unet_eval.py` writes `evaluation_results.json` in its model directory. Copy the model configuration and weights into the new directory to preserve the original test report.

```bash
mkdir -p runs/inference/checkpoints
cp runs/icellcnn/05_student/config_unet_v2.json runs/inference/
cp runs/icellcnn/05_student/checkpoints/best_model.pth runs/inference/checkpoints/
```

If the configuration still points to an existing checkpoint, the loader uses that path first. Check the **Loading checkpoint** line when you run inference.

## 2. Normalize the images

Use the [normalization settings](configuration.md#normalization) from training. Both example configurations use the defaults.

```bash
python Data_normalization.py --input new_images.pkl \
  --output runs/inference/normalized.pkl
```

The normalization step keeps the raw images alongside `normalized_images`. Pass only the normalized arrays under the key `image`, which the student reads. Run this Python snippet on your own trusted data.

```python
import pickle
from pathlib import Path

folder = Path("runs/inference")
with (folder / "normalized.pkl").open("rb") as handle:
    records = pickle.load(handle)
student_input = {
    pid: {"image": record["normalized_images"]}
    for pid, record in records.items()
}
with (folder / "input.pkl").open("wb") as handle:
    pickle.dump(student_input, handle, protocol=pickle.HIGHEST_PROTOCOL)
```

## 3. Predict masks

```bash
python Unet_eval.py --work-dir runs/inference \
  --test-pkl runs/inference/input.pkl \
  --output-pkl runs/inference/predictions.pkl
```

In `predictions.pkl`, each patient's `Unet_preds` list contains one mask per input image, in the same order. Pixel values are **0** for background and **255** for cells. Check `inference_stats.tsv` for per-patient timing.

## 4. Measure cells

The ICellCNN-SS quick start keeps areas in square pixels. Use the same setting here for comparable images. If you have calibrated pixel spacing, [adjust the area scale](pipeline.md#area-calibration) for your instrument.

```bash
python Morphology_extraction.py --input runs/inference/predictions.pkl \
  --output-dir runs/inference/morphology --model-keys Unet_preds \
  --area-scale 1.0
```

Look for `<patient>_Unet_preds_morphology.csv` in the morphology directory. The [results tutorial](results.md#3-check-per-cell-measurements) explains how to relate a cell measurement to its source frame.
