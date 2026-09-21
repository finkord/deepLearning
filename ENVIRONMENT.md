# Environment & Stack Architecture

This document describes how the development environment is configured, the technology stack in use, and the commands used to set up and operate the environment.

---

## 1. Overview & Architecture

This repository uses **[uv](https://docs.astral.sh/uv/)** (Astral's fast Python package and project manager) to manage dependencies, virtual environments, and CLI tools.

### Key Architectural Principles
- **Decoupled Tooling & Runtime**: Jupyter Lab runs in an isolated tool sandbox via `uv tool run`, avoiding dependency conflicts with machine learning libraries.
- **Dedicated Virtual Environment**: Project dependencies (`torch`, `numpy`, `pandas`) live strictly inside the local `.venv`.
- **Bridge via IPyKernel**: The local virtual environment is exposed to Jupyter Lab as a custom kernel named `Python (deeplearning venv)`.

```
┌────────────────────────────────────────────────────────┐
│  Host System (Linux, CUDA Drivers, GPU)                │
└────────────────────────────────────────────────────────┘
          ▲                                    ▲
          │                                    │
┌──────────────────────┐             ┌─────────────────────┐
│  uv tool sandbox     │             │  Project `.venv`    │
│  (Jupyter Lab UI)    │◄───Kernel───┤  - Python 3.12      │
│                      │   Bridge    │  - PyTorch (CUDA)   │
│  uv tool run jupyter │             │  - NumPy, Pandas    │
│                      │             │  - ipykernel        │
└──────────────────────┘             └─────────────────────┘
```

---

## 2. Technology Stack

| Component | Version / Spec | Purpose |
| :--- | :--- | :--- |
| **Python** | `>=3.12` | Core programming language runtime |
| **uv** | Latest | Environment manager, package resolver, and tool runner |
| **PyTorch (`torch`)** | `2.14.0+cu130` | Deep Learning framework with CUDA GPU acceleration |
| **NumPy (`numpy`)** | `>=2.5.3` | N-dimensional array processing and mathematical operations |
| **Pandas (`pandas`)** | `>=3.0.6` | Tabular data analysis and manipulation |
| **ipykernel** | `>=7.3.0` *(dev)* | Kernel connector allowing Jupyter to execute code in `.venv` |
| **Jupyter Lab** | Standalone tool | Interactive notebook development environment |

---

## 3. Setup Commands (Step-by-Step)

The environment was configured using the following commands:

### Step 1: Project Initialization
Created the initial project structure and `pyproject.toml`:
```bash
uv init
```

### Step 2: Core Deep Learning & Data Science Dependencies
Added runtime dependencies for machine learning and data processing:
```bash
uv add torch numpy pandas
```
> **Note**: `uv` automatically resolved and installed PyTorch alongside NVIDIA CUDA 13 runtime libraries (`nvidia-cuda-runtime`, `nvidia-cudnn-cu13`, `nvidia-cublas`, etc.) for GPU acceleration.

### Step 3: Development Dependencies (`ipykernel`)
Added `ipykernel` as a development dependency:
```bash
uv add --dev ipykernel
```

### Step 4: Register Kernel with Jupyter
Registered the project virtual environment as a named Jupyter kernel available to any Jupyter interface:
```bash
uv run python -m ipykernel install --user --name deeplearning --display-name "Python (deeplearning venv)"
```
- **Registered Path**: `~/.local/share/jupyter/kernels/deeplearning/kernel.json`
- **Kernel Name**: `deeplearning`
- **Display Name**: `Python (deeplearning venv)`

### Step 5: Launch Jupyter Lab
Ran Jupyter Lab without polluting the project dependencies:
```bash
uv tool run --from jupyter-core jupyter lab
# or
uv tool run jupyter lab
```

---

## 4. Everyday Workflow & Cheat Sheet

### Starting the Environment
Run Jupyter Lab from the project root:
```bash
uv tool run --from jupyter-core jupyter lab
```
When opening or creating a notebook (`.ipynb`), select the kernel:
`Python (deeplearning venv)` from the top-right kernel picker.

### Managing Dependencies
- **Add runtime package** (e.g., `matplotlib`, `scikit-learn`, `torchvision`):
  ```bash
  uv add matplotlib scikit-learn torchvision
  ```
- **Add development tool** (e.g., `pytest`, `ruff`):
  ```bash
  uv add --dev pytest ruff
  ```
- **Remove package**:
  ```bash
  uv remove <package-name>
  ```
- **Sync/rebuild environment from `pyproject.toml` and `uv.lock`**:
  ```bash
  uv sync
  ```

### Running Scripts Directly
Execute any Python script directly inside the `.venv` context:
```bash
uv run python main.py
```

### Checking Environment & Kernels
- **List installed packages**:
  ```bash
  uv pip list
  ```
- **List registered Jupyter kernels**:
  ```bash
  uv run jupyter kernelspec list
  ```
- **Check CUDA / PyTorch availability**:
  ```bash
  uv run python -c "import torch; print('CUDA available:', torch.cuda.is_available(), '| Devices:', torch.cuda.device_count())"
  ```

---

## 5. Verification
A diagnostic test notebook is included in the project:
- **`test.ipynb`**: Tests basic math execution, runtime environment details, library imports, CUDA GPU acceleration, and rich display rendering.
