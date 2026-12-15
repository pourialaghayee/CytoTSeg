# Installation

Install the pipeline from source in an isolated Python environment. The final check runs without a dataset.

## Requirements

- **Python** 3.10 or newer. The automatic checks on GitHub use Python 3.11.
- **GPU (recommended).** An NVIDIA GPU with CUDA is strongly recommended. CytoTSeg also runs on a CPU, but the teacher and the student search are then much slower.

## 1. Get the code

```bash
git clone https://github.com/pourialaghayee/CytoTSeg.git
cd CytoTSeg
```

## 2. Create an isolated environment

=== "venv (Linux / macOS)"

    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    ```

=== "venv (Windows PowerShell)"

    ```powershell
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    ```

=== "conda"

    ```bash
    conda create -n cytotseg python=3.11
    conda activate cytotseg
    ```

## 3. Install PyTorch for your GPU

For GPU use, install the PyTorch build that matches your CUDA version. Use the command from the [official PyTorch installation page](https://pytorch.org/get-started/locally/).

If you skip this step, the next step installs the default PyTorch build from PyPI.

## 4. Install the dependencies

```bash
python -m pip install -r requirements.txt
```

This installs NumPy, OpenCV, pandas, SciPy, scikit-image, scikit-learn, PyTorch, Optuna, Cellpose, Matplotlib and seaborn.

!!! note "Cellpose version"
    `requirements.txt` pins `cellpose>=3.1,<4` on purpose. The teacher used in the study is the legacy Cellpose **Cyto2** model, and Cellpose 4 uses a different model family.

## 5. Check the installation

```bash
python -c "import torch, cellpose; print('CUDA available:', torch.cuda.is_available())"
python main.py all --config configs/icellcnn.example.json --from-step normalize --dry-run
```

- **First command:** tells you whether PyTorch can use your GPU.
- **Second command:** previews the seven stages of the ICellCNN-SS example without loading any images or running a model.

[Start with ICellCNN-SS :material-arrow-right:](quickstart.md){ .md-button .md-button--primary }
