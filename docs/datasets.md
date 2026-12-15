# Datasets

The study used four public cytometry datasets. Download the data separately from the linked records. To train your first student, start with the [ETH-CLL tutorial](quickstart.md).

| Dataset | Context | Modality | Access |
| --- | --- | --- | --- |
| ETH-CLL | Chronic lymphocytic leukemia and control samples | Viscoelastic deformability cytometry | [Zenodo, DOI 10.5281/zenodo.20326516](https://doi.org/10.5281/zenodo.20326516) |
| Guck-MDS | Myelodysplastic syndrome (CD34+ cells) | Real-time deformability cytometry | [Zenodo record 5655848](https://zenodo.org/records/5655848) |
| Guck-WBC | White blood cells | Deformability cytometry | [MPL data repository](https://dcor.mpl.mpg.de/organization/raw_data_wbc_classification) |
| ICellCNN-SS | Sézary syndrome (T cells) | Imaging flow cytometry | [Zenodo record 5391155](https://zenodo.org/records/5391155) |

## Downloads

- **ETH-CLL:** one archive, `ETH_DATA_CytoTseg_Paper.zip` (about 0.1 GB). It holds 10 CLL and 10 Control patients with 48,769 images in total, all recorded at 400 Hz.
- **Guck-MDS:** one archive of about 1.2 GB.
- **ICellCNN-SS:** one archive of about 2.2 GB.
- **Guck-WBC:** see the data repository.

## Choose a cleaning preset

- **ETH-CLL** is read directly by the `prepare` stage. Follow the [Quick start](quickstart.md).
- **The other three** come in their own formats. Convert them to a patient pickle first, as described in [Train on your data](own-data.md), and use the matching cleaning preset:

| Dataset | Cleaning preset (`data.dataset`) |
| --- | --- |
| ETH-CLL | `eth400` (`eth1500` for 1500 Hz recordings) |
| Guck-MDS | `guck2022` |
| Guck-WBC | `guck2025` |
| ICellCNN-SS | `icellcnn` |

When you use a dataset, please also cite the publication named on its record.
