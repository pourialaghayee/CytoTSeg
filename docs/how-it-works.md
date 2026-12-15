# How it works

CytoTSeg trains a small U-Net, the **student**, to reproduce the masks of a larger segmentation model, the **teacher**. This approach is called knowledge distillation. The teacher supplies training labels so you can train the student without drawing masks by hand.

<figure markdown>
[![Cytometry images, teacher segmentation, student selection, and classification from cell morphology](assets/figures/CytoTSeg_workflow.png)](assets/figures/CytoTSeg_workflow.png)
<figcaption>From cytometry images to cell measurements. Select the diagram to enlarge it.</figcaption>
</figure>

## From images to training masks

Each grayscale image is clipped at its 1st and 99th intensity percentiles and scaled to the range 0–1 by default. Cellpose Cyto2 labels individual cells. A [cleaning step](pipeline.md#clean-teacher) removes implausible objects based on size, shape and proximity to the image border.

The split groups images by patient. By default, the donor with the most images in each group supplies the training set. When counts tie, the first donor ID in sorted order wins. In the [ICellCNN-SS example](quickstart.md), those donors are SS1 and HD1. All remaining patients form the test set. Within the training set, 15% of images are reserved for validation.

!!! tip "Choosing a teacher"
    The student learns from the teacher's errors as well as its successes. For a new instrument or cell type, compare candidate teachers with a small set of manual annotations before [training on your data](own-data.md#5-use-another-teacher).

## The student network

The student is a U-Net with two size settings:

- **Depth**, 1 to 4: the number of down-sampling levels.
- **Base channels**, 1 to 32: the number of feature maps at the first level. It doubles at every level.

The building blocks:

- **Each level:** two 3×3 convolutions, each followed by Group Normalization and a LeakyReLU activation.
- **Encoder:** down-samples with 2×2 max pooling.
- **Decoder:** up-samples with 2×2 transposed convolutions, and joins the matching encoder features through skip connections.
- **Output:** a final 1×1 convolution gives the cell probability of each pixel.

## The student search

Optuna compares candidate U-Nets on two objectives, **higher validation Dice** and **fewer trainable parameters**. The Pareto front contains the candidates for which neither objective can improve without making the other worse.

By default, CytoTSeg selects the smallest model on that front reaching 95% of the best Dice. For example, if the best Dice is 0.90, a model with a Dice of 0.855 qualifies. The selected architecture is trained again from scratch. A separate search from 0.30 to 0.70 then selects the pixel probability threshold with the highest validation Dice.

### Search space

| Setting | Values searched |
| --- | --- |
| Depth | 1, 2, 3, 4 |
| Base channels | 1, 2, 4, 8, 12, 16, 24, 32 |
| Batch size | 32, 64, 128, 256, 512 |
| Augmentation | `minimal`, `light`, `light_strict` |
| Start learning rate | 5·10⁻⁵ to 2·10⁻⁴ (log scale) |
| Weight decay | 10⁻⁵ to 10⁻³ (log scale) |
| Cell-pixel weight scale | 0.4 to 0.8 |

- **Sampler.** Optuna's NSGA-II sampler, with two objectives: maximize validation Dice and minimize trainable parameters.
- **Training.**
    - Every candidate is trained with Adam and a cosine learning-rate decay.
    - It uses mixed precision on a GPU.
    - Early stopping watches validation Dice, with a patience of 15 epochs and at most 100 epochs.
- **Loss.** Weighted binary cross-entropy plus Dice loss.
    - The weight of cell pixels is the background-to-cell pixel ratio of the training masks, times the searched scale.
- **Augmentation presets.**
    - `minimal`: random horizontal flips.
    - `light`: horizontal and vertical flips, rotation up to ±15°, and brightness and contrast changes up to ±15%.
    - `light_strict`: flips, rotation up to ±10°, and brightness changes up to ±10%.
- **Validation.** 15% of the training images are kept aside.
- **Memory.** Candidates that run out of GPU memory are skipped.
- **Resuming.** The search is stored in an SQLite file, so an interrupted search continues where it stopped.

## Evaluation on held-out patients

The student predicts binary masks for the test patients. Dice, IoU, precision and recall measure agreement with the cleaned teacher masks. The pipeline also records inference speed and measures [19 shape features](pipeline.md#morphology) per object.

## Downstream classification

- **Per-patient summary.** For every cell feature, the mean, median, standard deviation and coefficient of variation are computed per patient.
- **Classifiers.** Three standard ones are compared: random forest, support vector machine (RBF kernel) and logistic regression.
    - Features are standardized.
    - The classes are weighted so that they are balanced.
- **Nested cross-validation.** Both loops are stratified; by default there are 3 outer and 2 inner folds.
    - Features are ranked with an ANOVA F-test.
    - The inner loop chooses how many features to keep (5, 10, 20 or all) by AUC. When several choices are within 0.02 AUC of the best, F1 decides between them.
- **Reported metrics:** F1 score and AUC.

See [Benchmarks and example masks](benchmarks.md) for the study results, or [inspect your own run](results.md).
