# Benchmarks and example masks

The study compared a Cellpose Cyto2 teacher with compact U-Net students on [four cytometry datasets](datasets.md). The selected students had **1,284 to 9,672 trainable parameters**. The teacher had about 6.6 million.

## Study results

| Dataset | Student time for 2,000 images | Speedup over teacher | Area correlation (*r*) | Deformation correlation (*r*) |
| --- | ---: | ---: | ---: | ---: |
| ETH-CLL | 220 ms | 3,818× | 0.996 | 0.992 |
| Guck-MDS | 940 ms | 2,128× | 0.979 | 0.961 |
| Guck-WBC | 580 ms | 2,759× | 0.998 | 0.998 |
| ICellCNN-SS | 1,280 ms | 1,875× | 0.973 | 0.920 |

The table summarizes panels **c–f** below. Timings come from the study system with an NVIDIA RTX A6000 GPU. They describe segmentation performance under the study conditions. Training and model selection take additional time.

<figure markdown>
[![Classification scores, segmentation times, morphology correlations and example contours across four datasets](assets/figures/CytoTSeg_performance_summary.png)](assets/figures/CytoTSeg_performance_summary.png)
<figcaption>Study results. Select the figure to view it at full resolution.</figcaption>
</figure>

## Reading the figure

- **a–b · Classification.** F1 and AUC measure how well classifiers distinguish groups using features extracted from each set of masks.
- **c–d · Speed.** Panel c compares teacher and student inference times. Panel d shows the student time for 2,000 images. Both time axes use logarithmic scales.
- **e–f · Morphology.** Each point compares a measurement from teacher and student masks. Strong correlation can coexist with a systematic difference in area or deformation. Check the points against the diagonal.
- **g · Segmentation.** Each column follows the same cell from input image to teacher contour (green) and student contour (red).

The [evaluation report](results.md) measures pixel overlap with cleaned teacher masks. To assess accuracy against human annotations, use an independently labeled test set.

## ETH-CLL image gallery

Each column pairs a grayscale frame with its binary mask. Red pixels mark the foreground and blue pixels mark the background. Some frames have no detected cell. For example, frame 1491 in CLL_0 has an empty mask.

=== "CLL_0"

    [![Five CLL_0 frames and masks, including empty frame 1491](assets/figures/CLL_0_comparison.png)](assets/figures/CLL_0_comparison.png)

=== "CLL_6"

    [![Five CLL_6 frames and masks](assets/figures/CLL_6_comparison.png)](assets/figures/CLL_6_comparison.png)

=== "Control_6"

    [![Five Control_6 frames and masks](assets/figures/Control_6_comparison.png)](assets/figures/Control_6_comparison.png)

=== "Control_7"

    [![Five Control_7 frames and masks](assets/figures/Control_7_comparison.png)](assets/figures/Control_7_comparison.png)

[Run the ETH-CLL example](quickstart.md){ .md-button } [Cite the study](citation.md){ .md-button }
