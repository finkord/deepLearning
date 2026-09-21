# Environment & Stack Architecture

This document describes how the development environment is configured, the technology stack in use, setup commands for Linux and Windows, and how to work with both Jupyter Lab and VS Code.

---

## 1. Overview & Architecture

This repository uses **[uv](https://docs.astral.sh/uv/)** (Astral's fast Python package and project manager) to manage dependencies, virtual environments, and CLI tools.

### Key Architectural Principles
- **Decoupled Tooling & Runtime**: Jupyter Lab runs in an isolated tool sandbox via `uv tool run`, avoiding dependency conflicts with machine learning libraries.
- **Dedicated Virtual Environment**: Project dependencies (`torch`, `numpy`, `pandas`) live strictly inside the local `.venv`.
- **Bridge via IPyKernel**: The local virtual environment is exposed as a custom kernel named `Python (deeplearning venv)`.
- **Cross-Platform Compatibility**: Works identically on Linux and Windows.
- **Native VS Code Integration**: VS Code can execute notebooks directly via `.venv` without needing a running Jupyter Lab server.

```
┌──────────────────────────────────────────────────────────────────┐
│  Host System (Linux / Windows, CUDA Drivers, GPU)                │
└──────────────────────────────────────────────────────────────────┘
            ▲                                    ▲
            │                                    │
  ┌──────────────────────┐             ┌─────────────────────┐
  │  uv tool sandbox     │             │  Project `.venv`    │
  │  (Jupyter Lab UI)    │◄───Kernel───┤  - Python 3.12      │
  │                      │   Bridge    │  - PyTorch (CUDA)   │
  │  uv tool run jupyter │             │  - NumPy, Pandas    │
  │                      │             │  - ipykernel < 7    │
  └──────────────────────┘             └──────────┬──────────┘
                                                  ▲
                                         Direct   │
                                       Execution  │
                                                  ▼
                                       ┌─────────────────────┐
                                       │  VS Code Notebook   │
                                       │  (Jupyter Ext)      │
                                       └─────────────────────┘
```

---

## 2. Technology Stack

| Component | Version / Spec | Purpose | Notes |
| :--- | :--- | :--- | :--- |
| **Python** | `>=3.12` | Core programming language runtime | Standardized via `.python-version` |
| **uv** | Latest | Environment manager, package resolver, and tool runner | Written in Rust; fast resolution |
| **PyTorch (`torch`)** | `2.14.0+cu130` | Deep Learning framework with CUDA GPU acceleration | Bundles NVIDIA CUDA runtime wheels |
| **NumPy (`numpy`)** | `>=2.5.3` | N-dimensional array processing and mathematics | Core ML dependency |
| **Pandas (`pandas`)** | `>=3.0.6` | Tabular data analysis and manipulation | Data preprocessing |
| **ipykernel** | `<7` (`6.31.0`) *(dev)* | Kernel connector allowing Jupyter & VS Code to run `.venv` | Pinned to `<7` for VS Code stability |
| **Jupyter Lab** | Standalone tool | Interactive notebook development environment | Run via `uv tool run` |

> **Why `ipykernel<7`?**  
> `ipykernel 7.x` introduced new subshell message-handling changes that can cause VS Code's Jupyter extension to hang infinitely during the connection handshake. The `6.x` release is stable and fully compatible with all IDEs and Jupyter frontends.

---

## 3. Setup Commands (Step-by-Step)

### Step 1: Project Initialization
Created the project structure and `pyproject.toml`:
```bash
uv init
```

### Step 2: Core Dependencies (PyTorch, NumPy, Pandas)
Added runtime packages:
```bash
uv add torch numpy pandas
```
> `uv` automatically resolves and downloads PyTorch alongside the required NVIDIA CUDA 13 wheels (`nvidia-cuda-runtime`, `nvidia-cudnn-cu13`, `nvidia-cublas`, etc.).

### Step 3: Development Dependencies (`ipykernel<7`)
Added `ipykernel` pinned to version 6.x:
```bash
uv add --dev "ipykernel<7"
```

### Step 4: Register Kernel with Jupyter
Registered the local `.venv` as a named kernel available to any Jupyter interface:
```bash
uv run python -m ipykernel install --user --name deeplearning --display-name "Python (deeplearning venv)"
```
- **Registered Path (Linux)**: `~/.local/share/jupyter/kernels/deeplearning/kernel.json`
- **Registered Path (Windows)**: `%APPDATA%\jupyter\kernels\deeplearning\kernel.json`
- **Kernel Name**: `deeplearning`
- **Display Name**: `Python (deeplearning venv)`

---

## 4. Running the Environment

You have two ways to work with notebooks:

### Option A: Jupyter Lab in the Browser
Launch Jupyter Lab in an isolated sandbox:
```bash
uv tool run --from jupyter-core jupyter lab
# or
uv tool run jupyter lab
```
In the Jupyter Lab UI, open any notebook and select **`Python (deeplearning venv)`** from the top-right kernel dropdown.

### Option B: VS Code Native Notebooks
You do **not** need Jupyter Lab running in a terminal when using VS Code:
1. Open any `.ipynb` file (e.g. `test.ipynb`).
2. Click the **Kernel Selector** in the top-right corner.
3. Select **Python Environments...** $\rightarrow$ **`.venv (Python 3.12.3)`** (or **Jupyter Kernel...** $\rightarrow$ **`Python (deeplearning venv)`**).
4. Run cells with `Shift + Enter`.

> **VS Code Troubleshooting**:  
> If the kernel appears stuck on *"Connecting..."*, reload the VS Code window:  
> Press `Ctrl + Shift + P` $\rightarrow$ run **`Developer: Reload Window`**.

---

## 5. Teammate Setup Guide (Windows & Linux)

When a teammate clones this repository, they can replicate the exact environment in seconds:

### On Linux / macOS:
```bash
# 1. Clone repository
git clone https://github.com/finkord/deepLearning.git
cd deepLearning

# 2. Sync all dependencies into .venv
uv sync

# 3. Register the local kernel
uv run python -m ipykernel install --user --name deeplearning --display-name "Python (deeplearning venv)"

# 4. Open in VS Code or run Jupyter Lab
uv tool run --from jupyter-core jupyter lab
```

### On Windows (PowerShell):
```powershell
# 1. Install uv (if not installed yet)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# 2. Enable long paths in Git (recommended for PyTorch wheels)
git config --system core.longpaths true

# 3. Clone and navigate into the repository
git clone https://github.com/finkord/deepLearning.git
cd deepLearning

# 4. Sync environment
uv sync

# 5. Register kernel
uv run python -m ipykernel install --user --name deeplearning --display-name "Python (deeplearning venv)"

# 6. Run Jupyter Lab or open in VS Code
uv tool run --from jupyter-core jupyter lab
```

> **Windows Requirements**:  
> - Windows teammates only need standard up-to-date **NVIDIA GPU drivers**. The CUDA runtime libraries are installed automatically inside `.venv` via `uv`. No manual CUDA Toolkit installation is needed.

---

## 6. Daily Workflow Cheat Sheet

| Task | Command |
| :--- | :--- |
| **Start Jupyter Lab** | `uv tool run --from jupyter-core jupyter lab` |
| **Add a package** | `uv add <package-name>` (e.g., `uv add matplotlib torchvision`) |
| **Add a dev package** | `uv add --dev <package-name>` |
| **Remove a package** | `uv remove <package-name>` |
| **Re-sync `.venv`** | `uv sync` |
| **Run a Python script** | `uv run python main.py` |
| **List installed packages** | `uv pip list` |
| **List registered kernels** | `uv run jupyter kernelspec list` |
| **Verify PyTorch & CUDA** | `uv run python -c "import torch; print('CUDA:', torch.cuda.is_available())"` |

---

## 7. Verification
Run all cells in **`test.ipynb`** to test:
- Kernel responsiveness and timing.
- Runtime Python and virtual environment path.
- Library availability (`torch`, `numpy`, `pandas`, etc.).
- NVIDIA CUDA GPU acceleration and tensor operations.
- Rich HTML/Markdown and graphic rendering.
