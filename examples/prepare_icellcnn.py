"""Prepare the ICellCNN-SS quick start from Zenodo record 5391155."""

import argparse
import pickle
import random
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to ImageFlowCytometryTcellData.zip")
    parser.add_argument("--work-dir", type=Path, default=Path("runs/icellcnn"))
    parser.add_argument("--per-donor", type=int, default=64)
    args = parser.parse_args()
    if args.per_donor < 1:
        parser.error("--per-donor must be positive")

    # The existing split uses CLL_ for the positive group and Control_ for controls.
    # Preserve the original SS/HD donor ID, including across recording subfolders.
    groups = {f"SS{i}": "CLL" for i in range(1, 6)}
    groups.update({f"HD{i}": "Control" for i in range(1, 5)})
    target = args.work_dir / "00_prepared" / "data_400.pkl"
    if target.exists():
        parser.error(f"{target} already exists. Resume at normalize or choose a new --work-dir.")

    rng = random.Random(42)
    records = {}
    with ZipFile(args.archive.expanduser()) as archive:
        by_donor = {donor: [] for donor in groups}
        for name in archive.namelist():
            parts = name.split("/")
            if (len(parts) == 4 and parts[0] == "ImageFlowCytometryTcellData"
                    and parts[1] in groups and name.lower().endswith(".png")):
                by_donor[parts[1]].append(name)

        for donor, group in groups.items():
            files = sorted(by_donor[donor])
            if len(files) < args.per_donor:
                parser.error(f"Found {len(files)} PNGs for {donor}, need {args.per_donor}. "
                             "Check the ZIP and --per-donor.")
            names = rng.sample(files, args.per_donor)
            images = []
            for name in names:
                data = np.frombuffer(archive.read(name), dtype=np.uint8)
                image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise ValueError(f"Cannot decode {name}")
                images.append(image)
            records[f"{group}_{donor}"] = {"images": images, "source_files": names}

    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as handle:
        pickle.dump(records, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Prepared {len(records) * args.per_donor} images from {len(records)} donors in {target}")


if __name__ == "__main__":
    main()
