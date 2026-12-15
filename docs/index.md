---
title: CytoTSeg
hide:
  - toc
---

<div class="intro" markdown>
<div class="summary" markdown>

# Cyto<span>TSeg</span>

**Single-cell segmentation for imaging cytometry**

Train a compact U-Net to reproduce Cellpose masks on your own images. Use the trained model to segment new cells and measure their shape without running Cellpose again.

[Get started :material-arrow-right:](installation.md){ .md-button .md-button--primary }
[How it works](how-it-works.md){ .md-button }

</div>
<div class="samples" markdown>

<div class="sample-heading">
  <strong>Segmentation examples</strong>
  <select aria-label="Choose a dataset for the segmentation examples">
    <option value="icell">ICellCNN-SS</option>
    <option value="eth">ETH-CLL</option>
    <option value="mds">Guck-MDS</option>
    <option value="wbc">Guck-WBC</option>
  </select>
</div>
<div class="sample-grid">
  <span>Image</span>
  <span>Teacher</span>
  <span>Student</span>
  <div class="micrographs">
    <img src="assets/figures/CytoTSeg_performance_summary.png" alt="Four cells from the selected dataset, with matching teacher contours in green and student contours in red.">
  </div>
</div>

[View full figure and benchmarks :material-arrow-right:](benchmarks.md#study-results)

</div>
</div>

## Tutorials

<div class="grid cards guides" markdown>

-   :material-play-circle-outline: **[Start with ICellCNN-SS](quickstart.md)**

    Train a student on T-cell images and check its masks on held-out donors.

-   :material-microscope: **[Use your own data](own-data.md)**

    Prepare grayscale images, choose a teacher and check the cleaning settings.

-   :material-image-filter-center-focus: **[Segment new images](inference.md)**

    Load a trained student and generate binary masks for unlabeled images.

</div>

## Explore the workflow

| Task | Documentation |
| --- | --- |
| Understand how CytoTSeg selects a student | [Model selection](how-it-works.md#the-student-search) · [Benchmarks](benchmarks.md) |
| Configure a run or resume a stage | [Configuration](configuration.md) · [Pipeline stages](pipeline.md) · [Command line](cli.md) |
| Run the ETH-CLL example with patient classification | [ETH-CLL tutorial](eth-cll.md) |
| Check masks and measure cells | [Inspect results](results.md) · [Output files](outputs.md) |
| Reproduce or cite the study | [Datasets](datasets.md) · [Citation and license](citation.md) |

The repository includes the training pipeline and example configurations. Download the data separately and train a student to create the model weights.
