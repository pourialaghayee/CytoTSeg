# Inspect results

After the [ETH-CLL quick start](quickstart.md), check the score, inspect individual cells and review the measurements. Run the Python examples in order from the repository root. Change `run` if you used a different output directory.

## 1. Read the evaluation report

```python
import json
from pathlib import Path

run = Path("runs/eth_cll_400")
report = json.loads((run / "05_student/evaluation_results.json").read_text())
scores = report["overall"]
print("Test images:", scores["n_images_total"])
print("Mean Dice across images:", scores["dice_overall_mean"])
print("Mean Dice across patients:", scores["dice_per_patient_mean"])
print("Images per second:", scores["images_per_second"])
```

The first Dice average gives each **image** equal weight. The second averages each **patient's** mean Dice, so a patient with many frames has the same weight as a patient with few frames.

Both compare student masks with cleaned teacher masks. A high score can still reflect systematic errors inherited from the teacher. When you [segment unlabeled images](inference.md), the report contains timing information and omits the Dice scores.

## 2. Compare masks on the same frame

The predictions file contains a record for each test patient. Choose a patient and a frame index to compare the normalized image with both masks. Only open pickle files from a trusted source.

```python
import pickle
import matplotlib.pyplot as plt

with (run / "06_predictions/test_unet_preds.pkl").open("rb") as handle:
    predictions = pickle.load(handle)

patient = sorted(predictions)[0]
record = predictions[patient]
index = 0

fig, axes = plt.subplots(1, 3, figsize=(8, 3))
for ax, key, title in zip(axes, ["image", "Ground_truth", "Unet_preds"],
                          ["Image", "Cleaned teacher", "Student"]):
    ax.imshow(record[key][index].squeeze(), cmap="gray")
    ax.set_title(title)
    ax.axis("off")
fig.suptitle(f"{patient} · frame index {index}")
plt.tight_layout()
plt.show()
```

Look for missing cells, merged neighbors and masks that extend into the channel wall. If both masks miss the same cells, check the [teacher diameter](configuration.md#teacher) and [cleaning limits](pipeline.md#clean-teacher) before increasing the student search budget.

!!! note "Optional prediction cleaning"
    With `evaluation.clean_predictions` enabled, morphology uses `test_unet_preds_cleaned.pkl`. Open that file to inspect the masks used for measurement. The evaluation report still describes the predictions before cleaning.

## 3. Check per-cell measurements

```python
import pandas as pd

table = run / "07_morphology" / f"{patient}_Unet_preds_morphology.csv"
cells = pd.read_csv(table)
print(cells[["SourceImageIdx", "Area", "Deformation", "Solidity"]].head())
print(cells[["Area", "Deformation"]].describe())
```

A frame may contain several cells or none. Use `SourceImageIdx` to trace a row back to its image. If a patient has no detected objects, check `07_morphology/cell_stats.tsv` before looking for a per-cell CSV.

For ETH-CLL, `Area` is in µm² at the default calibration. Deformation and solidity are dimensionless. See the [feature definitions and calibration](pipeline.md#morphology) for other instruments.

## 4. Review patient classification

If classification was enabled, open `08_classification/summary_report.txt` for the model comparison. Inspect individual folds in `nested_cv_k_selection.csv`. The classifier uses summaries of the cells from each patient, so the patient count determines the size of the cross-validation folds.

[Browse all output files](outputs.md){ .md-button } [Compare study results](benchmarks.md){ .md-button }
