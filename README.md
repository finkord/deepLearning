# Deep Learning Project

Deep Learning and Machine Learning experimentation workspace powered by Python 3.12, PyTorch (CUDA acceleration), NumPy, Pandas, Jupyter Lab, and VS Code.

## Quick Start

### Option A: VS Code
1. Open any notebook (e.g., [test.ipynb](file:///home/finkord/dev/deepLearning/test.ipynb)).
2. Click the Kernel Selector in the top right $\rightarrow$ select **`.venv (Python 3.12.3)`** (or **`Python (deeplearning venv)`**).
3. Run cells directly (no need to run a terminal server).

### Option B: Jupyter Lab (Browser)
```bash
uv tool run --from jupyter-core jupyter lab
```
In Jupyter Lab, select the **`Python (deeplearning venv)`** kernel from the top-right kernel picker.

---

## Hardware & Diagnostics
Run all cells in [test.ipynb](file:///home/finkord/dev/deepLearning/test.ipynb) to verify the Python runtime, PyTorch CUDA GPU acceleration, and rich outputs.

---

## Detailed Documentation
See [ENVIRONMENT.md](file:///home/finkord/dev/deepLearning/ENVIRONMENT.md) for:
- Full architecture & stack specifications.
- Step-by-step setup commands for **Linux** and **Windows** (PowerShell).
- Why `ipykernel<7` is pinned for IDE stability.
- Daily development cheat sheet.
