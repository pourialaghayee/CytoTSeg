# Datasets

Start with the [ICellCNN-SS quick start](quickstart.md) to train a student on a small sample of T-cell images. The [ETH-CLL tutorial](eth-cll.md) also covers patient classification.

## Downloads

| Dataset | Images | Download |
| --- | --- | --- |
| ICellCNN-SS | T cells from people with Sézary syndrome and healthy donors, imaged by flow cytometry | [Zenodo · 2.2 GB](https://zenodo.org/records/5391155) |
| ETH-CLL | Chronic lymphocytic leukemia and control samples, imaged by viscoelastic deformability cytometry | [Zenodo · 0.1 GB](https://doi.org/10.5281/zenodo.20326516) |
| Guck-MDS | CD34+ cells in myelodysplastic syndrome, imaged by real-time deformability cytometry | [Zenodo · 1.2 GB](https://zenodo.org/records/5655848) |
| Guck-WBC | White blood cells imaged by deformability cytometry | [MPL data repository](https://dcor.mpl.mpg.de/organization/raw_data_wbc_classification) |

## Prepare the images

**ICellCNN-SS.** Keep `ImageFlowCytometryTcellData.zip` intact. The [example importer](quickstart.md#2-prepare-the-sample) samples images across recording folders within each of the nine donors. All images from one donor stay in the same split. See the [original study](https://doi.org/10.1016/j.crmeth.2021.100094) for the imaging protocol.

**ETH-CLL.** Extract `ETH_DATA_CytoTseg_Paper.zip` and use the built-in `prepare` stage. The public archive includes 48,769 images from 10 CLL patients and 10 controls, all recorded at 400 Hz.

**Guck-MDS and Guck-WBC.** Convert each dataset to a [patient pickle](own-data.md#1-build-a-patient-pickle) before starting at `normalize`.

## Choose a cleaning preset

| Dataset | Cleaning preset (`data.dataset`) |
| --- | --- |
| ICellCNN-SS | `icellcnn` |
| ETH-CLL | `eth400` (`eth1500` for 1500 Hz recordings) |
| Guck-MDS | `guck2022` |
| Guck-WBC | `guck2025` |

Check the [cleaning thresholds](pipeline.md#clean-teacher) if the image scale changes. Please [cite the datasets](citation.md#citing-the-data) you use.
