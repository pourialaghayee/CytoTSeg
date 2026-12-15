# FAQ and troubleshooting

Find help with [installation](installation.md), [training](pipeline.md#train) and [input formats](own-data.md).

## Do I need a GPU?

No, but it is strongly recommended.

- `run.device` is `auto` by default, so the GPU is used whenever PyTorch can see one.
- On a CPU, the teacher stage and the student search can take a very long time.

## Why Cellpose 3 and not Cellpose 4?

The teacher in the study is the legacy Cellpose Cyto2 model, and Cellpose 4 uses a different model family. That is why `requirements.txt` pins `cellpose>=3.1,<4`.

## "CUDA was requested but PyTorch cannot access a CUDA device"

`run.device` is `cuda`, but PyTorch has no GPU support or cannot see the GPU. Two fixes:

- Install the PyTorch build for your CUDA version; see [Installation](installation.md#3-install-pytorch-for-your-gpu).
- Or set `run.device` to `auto` or `cpu`.

## The GPU runs out of memory

- **Teacher:** lower `teacher.chunk_size`, the number of images sent to Cellpose in one call.
- **Student search:** candidates that run out of memory are skipped automatically, and the search goes on.
- **Evaluation:** lower `evaluation.batch_size`.

## How long does a run take?

It depends on your hardware and data. The `train` stage takes by far the longest: by default it trains 200 candidates for up to 100 epochs each.

The [ICellCNN-SS quick start](quickstart.md) samples 64 images per donor and runs two trials. For ETH-CLL, see the [short test settings](eth-cll.md#2-configure-the-run).

## The run stopped. Do I have to start again?

No. Run the same command again.

- Finished stages are skipped.
- The student search continues from its saved study, `05_student/optuna_study.db`.
- `training.n_trials` counts all completed candidates across runs.

## How do I run one stage again?

Either delete that stage's output files, or use `--force` with `--from-step` and `--to-step`; see [Pipeline stages](pipeline.md#running-the-pipeline). `--force` applies to every selected stage.

## I changed a setting, but nothing happened

Stages whose outputs already exist are skipped, even after the configuration changed. Do one of these:

- use a new `run.work_dir`
- delete the outputs of the affected stages
- use `--force` for the affected stages

## "Need both classes. CLL=… Control=…"

The `split` stage found no patients of one group. Check two things:

- **Patient IDs** must start with `CLL_` and `Control_`; see [Your own data](own-data.md#2-name-the-patients-correctly).
- **`data.frequency`** must match your data. The public ETH-CLL data has only 400 Hz recordings, so with `1500` the pickles are empty.

## "Expected at least one of …/CLL or …/Control"

For ICellCNN-SS, run the [ZIP importer](quickstart.md#2-prepare-the-sample) once and include `--from-step normalize` in the pipeline command.

`data.raw_data_root` does not point to the folder that contains `CLL/` and `Control/`. For the public ETH-CLL data, that is the unzipped `ETH_DATA_CytoTseg_Paper` folder.

## Where are the trained models?

The repository contains neither the datasets nor trained checkpoints. Running the workflow creates the student in `05_student/`. See [Segment new images](inference.md) for how to reuse it.

## Can I see what will run, without running it?

Yes, in two ways:

- add `--dry-run` to the command
- run `python main.py show-config --config <your config>`

## Are pickle files safe?

Loading a pickle can run code. Only load pickles, datasets and checkpoints from sources you trust.

## Why are my run times different from the paper?

GPU timing depends on several things:

- the hardware and drivers
- the batch size and image size
- the selected student

The reported timings were measured on an NVIDIA RTX A6000 GPU with 128 GB RAM.

## Still stuck?

Open an [issue on GitHub](https://github.com/pourialaghayee/CytoTSeg/issues). Include the command you ran and the error message.
