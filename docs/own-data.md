# Train on your data

Use this tutorial to train a new student from grayscale images grouped by patient. If you already have a trained student, go to [Segment new images](inference.md).

For the public ICellCNN-SS ZIP, use the [quick start importer](quickstart.md#2-prepare-the-sample). For ETH-CLL, use the [ETH-CLL tutorial](eth-cll.md).

The raw image loader expects the ETH-CLL directory layout. For other layouts, save the images in a Python dictionary grouped by patient and start at `normalize`. The built-in training split requires two groups.

## 1. Build a patient pickle

A patient pickle is a dictionary with one entry per patient. Each entry holds a list of 2-D grayscale images (NumPy arrays):

```python
database = {
    "CLL_01":     {"images": [image_1, image_2, ...]},
    "Control_01": {"images": [image_1, image_2, ...]},
}
```

Images may differ in size. For example, with one folder of PNG files per patient:

```python
import pickle
from pathlib import Path

import cv2

source = Path("/path/to/my_data")              # one sub-folder per patient
database = {}
for patient_dir in sorted(p for p in source.iterdir() if p.is_dir()):
    images = [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in sorted(patient_dir.glob("*.png"))]
    database[patient_dir.name] = {"images": [im for im in images if im is not None]}

target = Path("runs/my_data/00_prepared/data_400.pkl")
target.parent.mkdir(parents=True, exist_ok=True)
with open(target, "wb") as handle:
    pickle.dump(database, handle, protocol=pickle.HIGHEST_PROTOCOL)
```

## 2. Name the patients correctly

The later stages decide each patient's group from its ID:

- **`split`** uses only patients whose ID starts with `CLL_` or `Control_`, and needs both groups.
- **`morphology` and `classify`** treat IDs starting with `CLL` as the positive class and all other IDs as the negative class.

For a different two-group study, use `CLL_<id>` for your positive group and `Control_<id>` for your negative group. Keep a separate mapping to the original sample IDs and group names. The reports retain the ETH-CLL labels.

!!! note
    To use other prefixes for the split alone, run `Train_test_split.py` yourself with `--cll-prefix` and `--control-prefix`. `main.py` always uses the defaults.

## 3. Write the configuration and start at `normalize`

Put the pickle at `<work_dir>/00_prepared/data_<frequency>.pkl`. With the default `frequency` of 400 that is `data_400.pkl`; the number is only a label here.

Save this minimal configuration as `configs/my_data.json`. Check the teacher diameter, cleaning preset and area calibration before starting a full run.

```json
{
  "data": {
    "raw_data_root": "/not/used/when/starting/at/normalize",
    "dataset": "eth400",
    "frequency": 400
  },
  "run": {"work_dir": "../runs/my_data", "device": "auto"},
  "teacher": {"model": "cyto2", "diameter": 30},
  "morphology": {"area_scale": 1.0}
}
```

```bash
python main.py all --config configs/my_data.json --from-step normalize --dry-run
```

- `raw_data_root` is required by `main.py`, but it is not read when you start at `normalize`.
- Use `--from-step normalize`. Without it, `prepare` runs because `data_1500.pkl` is missing, and it fails on the unused `raw_data_root`.
- Set `teacher.diameter` to the typical cell diameter in your images, in pixels, or leave it out so that Cellpose estimates it.
- Choose a cleaning preset using the thresholds below.
- This example keeps area in square pixels. Set [`area_scale`](pipeline.md#morphology) to the square of your pixel size in µm for measurements in µm². Built-in area plots assume µm².

After checking the commands and settings, remove `--dry-run` to start the workflow.

## 4. Choose or add a cleaning preset

`data.dataset` must be one of the presets in `Cleaning.py`: `eth400`, `eth1500`, `guck2022`, `guck2025` or `icellcnn`. Their limits are listed under [clean-teacher](pipeline.md#clean-teacher).

The limits depend on image scale and cell type, so check them for a new kind of image.

To add a preset:

1. Add a new entry to `DATASET_CONFIG` in **both** `Cleaning.py` and `Cleaning_student.py`:

    ```python
    "mydata": dict(diameter=30.0, min_area_px=200, min_circ=0.70, max_ar=4.0, max_def=0.40, edge_filter=False),
    ```

2. Set `"dataset": "mydata"` in your configuration.

| Field | Meaning |
| --- | --- |
| `min_area_px` | Smaller objects are removed (debris). |
| `min_circ` | Objects with a lower circularity, 4π*A*/*P*², are removed. |
| `max_ar` | Objects with a larger aspect ratio are removed. |
| `max_def` | Objects with a larger deformation, 1 − 2√(π*A*)/*P*, are removed. |
| `edge_filter` | `True` also removes large or band-shaped objects at the image border. |
| `diameter` | Stored with the preset; the cleaning rules do not use it. |

Look at a few teacher masks before and after cleaning. This is the step where a wrong limit silently removes good cells.

## 5. Use another teacher

`teacher.model` accepts any Cellpose model name supported by your Cellpose version, or the path to a trained Cellpose model file:

```json
"teacher": {"model": "/absolute/path/to/my_cellpose_model", "diameter": 30}
```

Different teachers suit different images. Compare a few candidates on a small set of manually annotated images first, then use the one that matches the annotations best.

### Fine-tune the teacher

`Fine_tune_cellpose.py` fine-tunes a Cellpose model on your annotated images:

```bash
python Fine_tune_cellpose.py \
  --input /path/to/annotated_datasets.pkl \
  --output-dir runs/cellpose_teacher \
  --datasets mydata
```

The annotated pickle holds, for each dataset, two dictionaries with the same sample keys: the images and the masks.

```python
annotated = {
    "mydata": {
        "image": {"sample_001": image, "sample_002": image, ...},
        "GT":    {"sample_001": mask,  "sample_002": mask,  ...},
    },
}
```

Samples with empty masks are skipped. 10% of the samples are kept for validation (`--validation-fraction`). The script prints the path of the trained model, which you then set as `teacher.model`.

## 6. Segment new images with a trained student

After training, [run the student on new images](inference.md) or [inspect the evaluation results](results.md).
