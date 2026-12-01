# LInFBP: CT Reconstruction

This repository provides learned-interpolation filtered backprojection (LInFBP), RED and LEARN combinations, and classical CT reconstruction baselines.

## Dataset

The default data loader uses paired full-dose and quarter-dose CT images from the **2016 NIH–AAPM–Mayo Clinic Low Dose CT Grand Challenge**.

- [AAPM challenge and dataset information](https://www.aapm.org/grandchallenge/lowdosect/)

- Download the reconstructed DICOM images and organize them as follows. The current loader expects `.IMA` files and the folder names shown below.

```text
data/
├── L067/
│   ├── full_1mm/
│   │   └── *.IMA
│   └── quarter_1mm/
│       └── *.IMA
├── L096/
│   ├── full_1mm/
│   └── quarter_1mm/
└── ...
```

## Installation

Use a Python environment with an NVIDIA GPU, CUDA-enabled PyTorch, ASTRA Toolbox, a CUDA Toolkit compatible with your PyTorch installation, and a C++ compiler.

Install the remaining dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Supported Models

Select a model with `--model`.

| Model | Command-line name | Trainable |
| --- | --- | --- |
| FBP | `fbp` | No |
| MR-FBP | `mrfbp` | No; fits each sinogram |
| SSR | `ssr` | No |
| ASD-POCS | `asd` | No |
| RED | `red` | Yes |
| RED + LInFBP | `red+linfbp` | Yes |
| LInFBP | `linfbp` or `LInFBP_L` | Yes |
| LEARN | `learn` | Yes |
| LEARN + LInFBP | `learn+linfbp` | Yes |

## Usage

Training and evaluation run through `main.py`. Dataset defaults are defined in `Utils/initParameter.py`, and command-line options are defined in `Utils/modelSelection.py`. Run commands from the repository root.

### 1. Training a Model

To start a new training session:

1. **Configure the dataset**: Check the patient lists in `Utils/initParameter.py` and provide the dataset root with `--root-path`.
2. **Select the model and acquisition**: Set `--model`, `--views`, and optionally `--low-dose`.
3. **Run**:

   ```bash
   python main.py --model linfbp --train --views 720 --root-path data --target-folder Results/linfbp720
   ```

To train a combination model using quarter-dose inputs:

```bash
python main.py --model red+linfbp --train --low-dose --views 90 --root-path data --target-folder Results/red_linfbp90
```

### 2. Evaluation / Testing

To evaluate a trained model and compute **PSNR**, **NMSE**, and **FSIM**:

1. **Match the checkpoint**: Select the model architecture and acquisition settings used during training.
2. **Select the test data**: Check `TestFolder` in `Utils/initParameter.py`.
3. **Run**:

   ```bash
   python main.py --model linfbp --test --views 720 --root-path data --checkpoint Results/linfbp720/Model_save/best_val_model_LInFBP_L.pkl --target-folder Results/linfbp720_test
   ```

### 3. Efficiency Benchmarking

Run the standalone benchmark to measure **parameter count**, **parameter size**, **running time**, and **throughput** for all nine models:

```bash
python benchmark_models.py
```

Results are printed together and saved to:

```text
Results/benchmark/benchmark.csv
Results/benchmark/benchmark.json
```
