# AdiFind Installation Guide

Three installation tracks are supported. Choose the one that fits your environment.

For a first-run walkthrough after setup, see [Quick Start](getting-started.md). For the full docs map, see [Documentation Index](index.md).

| Track | Best for |
|-------|----------|
| **A. Conda** (recommended) | Local workstations, laptops |
| **B. Docker** | Reproducible containers, cloud VMs |
| **C. Apptainer / Singularity** | Academic HPC clusters |

## Which section should I use?

| If you are installing on... | Start here |
|-----------------------------|------------|
| Linux workstation or laptop | [Track A1: Linux Conda Install (Recommended)](#track-a1-linux-conda-install-recommended) |
| Windows| [Track A2: Windows Conda Install](#track-a2-windows-conda-install) |
| Docker or cloud VM | [Track B: Docker](#track-b-docker) |
| HPC cluster | [Track C: Apptainer / Singularity (HPC)](#track-c-apptainer--singularity-hpc) |
| Custom pip environment | [Manual Installation (pip)](#manual-installation-pip) |

**RTX 50-series GPUs** can use the CUDA 12.8 option under [Manual Linux pip install](#manual-linux-pip-install). This path also works in WSL and was tested on an RTX 5090. The Conda setup and GPU container examples in this guide use CUDA 12.1. See [PyTorch's Blackwell support notes](https://pytorch.org/blog/pytorch-2.7/).

> **Models:** Standard wheels include all three model checkpoints (about 2.4 GiB). Building a wheel from source downloads them automatically unless they are already in `ADIFIND_CACHE_DIR`; allow sufficient disk space for the build. The Conda installers and container builds prepare the models automatically. For an editable pip install, run `adifind-download-models` after installation.

> **Distributing wheels:** The current bundled wheel exceeds [GitHub's 2 GiB release-asset limit](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases#storage-and-bandwidth-quotas) and [PyPI's default per-file limit](https://docs.pypi.org/project-management/storage-limits/). Use suitable external hosting or request a PyPI limit increase.

---

## Track A: Conda Environment

The Conda path installs Python 3.10, PyTorch below 2.16 and torchvision with the repo's CUDA 12.1 package selection, OpenSlide Python bindings, NumPy/SciPy/Pandas/scikit-image/OpenCV/tifffile/Matplotlib/tqdm, Jupyter support, Detectron2 from Git, Hugging Face Hub, and AdiFind with its model checkpoints.

Both convenience scripts resolve the repository root automatically, check for `conda` and `git`, and run lightweight post-install validation after creating the environment.

### Track A1: Linux Conda Install (Recommended)

Use this path for a normal Linux workstation, laptop, or Linux VM.

#### Linux prerequisites

- [Miniconda](https://docs.anaconda.com/miniconda/) or [Anaconda](https://www.anaconda.com/download)
- [Git](https://git-scm.com/downloads), required because `environment.yml` installs Detectron2 from a Git URL
- Optional: an NVIDIA driver if you want CUDA/GPU inference

Confirm both commands are available:

```bash
conda --version
git --version
```

#### Linux install steps

Clone the repository and run the Linux install script:

```bash
git clone https://github.com/meidelien/adifind.git
cd adifind
bash install.sh
```

When the script completes, activate the environment:

```bash
conda activate adifind
```

#### Linux validation

The install script already runs these checks. You can rerun them manually from the repository root. These validation commands do not require AdiFind model files or Hugging Face access.

```bash
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "import detectron2; print(f'Detectron2 {detectron2.__version__}')"
python -c "import openslide; print(f'OpenSlide {openslide.__library_version__}')"
python -c "import openslide; slide = openslide.OpenSlide('example_data/K106942.svs'); print(slide.dimensions); slide.close()"
adifind --help
python code/main.py --help
adifind example_data/K106942.svs --tissue_guidance --dry_run
python code/main.py example_data/K106942.svs --tissue_guidance --dry_run
```

`--dry_run` is the preferred validation command because it verifies repo-root pathing and entrypoint wiring without requiring model download or inference.

After validation, continue with [Quick Start](getting-started.md).

#### Linux direct Conda alternative

If you prefer not to use the script, run these equivalent Conda commands instead:

```bash
git clone https://github.com/meidelien/adifind.git
cd adifind
conda env create -f environment.yml
conda activate adifind
```

Then run the [Linux validation](#linux-validation) commands above.

### Track A2: Windows Conda Install

Use this path if you want to run AdiFind locally on Windows without Docker.

#### Windows prerequisites

- [Miniconda](https://docs.anaconda.com/miniconda/) or [Anaconda](https://www.anaconda.com/download)
- [Git for Windows](https://git-scm.com/download/win)
- [Visual Studio 2022 Build Tools](https://visualstudio.microsoft.com/downloads/), or Visual Studio 2022 with [Desktop development with C++](https://visualstudio.microsoft.com/vs/cplusplus/)
- An [NVIDIA driver](https://www.nvidia.com/en-us/drivers/) if you want GPU inference

In the Visual Studio installer, select the [Desktop development with C++](https://visualstudio.microsoft.com/vs/cplusplus/) workload:

![Visual Studio Build Tools 2022 installer with Desktop development with C++ selected.](../media/vstudio2022_cpp.png)

[Visual Studio 2022 Build Tools](https://visualstudio.microsoft.com/downloads/) with the [Desktop development with C++](https://visualstudio.microsoft.com/vs/cplusplus/) workload is required so Detectron2 can build correctly when the Conda environment installs it from Git.

These prerequisites matter because `environment.yml` currently creates the Conda environment and then pip-installs Detectron2 from Git. On Windows, that Detectron2 step needs Git plus a working C++ build toolchain.

#### Windows install steps

From `cmd.exe`:

```cmd
git clone https://github.com/meidelien/adifind.git
cd adifind
install.bat
```

From PowerShell:

```powershell
git clone https://github.com/meidelien/adifind.git
cd adifind
.\install.bat
```

`install.bat` creates the Conda environment, checks the model checkpoints, and runs validation, so it has the same Windows prerequisites as the direct Conda command.

When the script completes, activate the environment:

```bash
conda activate adifind
```

#### Windows validation

The install script already runs these checks. You can rerun them manually from the repository root. These validation commands do not require AdiFind model files or Hugging Face access.

```bash
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "import detectron2; print(f'Detectron2 {detectron2.__version__}')"
python -c "import openslide; print(f'OpenSlide {openslide.__library_version__}')"
python -c "import openslide; slide = openslide.OpenSlide('example_data/K106942.svs'); print(slide.dimensions); slide.close()"
adifind --help
python code/main.py --help
adifind example_data/K106942.svs --tissue_guidance --dry_run
python code/main.py example_data/K106942.svs --tissue_guidance --dry_run
```

If `import openslide` fails on Windows because the DLLs are not being found automatically, download OpenSlide from the [OpenSlide download page](https://openslide.org/download/) and set `OPENSLIDE_PATH` before rerunning the verification commands:

```powershell
$env:OPENSLIDE_PATH = "C:\OpenSlide\bin"
```

```cmd
set "OPENSLIDE_PATH=C:\OpenSlide\bin"
```

If you want to use local model directories on Windows, use the PowerShell or `cmd.exe` examples in [Model Configuration](#model-configuration).

#### Windows fallback if Detectron2 source build fails

If `conda env create -f environment.yml` fails while building Detectron2 on Windows, check the [build prerequisites](#detectron2-build-errors-on-windows) and retry. For a separate native Python environment, follow [Manual Windows pip install](#manual-windows-pip-install). If the native build remains blocked, use [Docker](#track-b-docker) or the [Linux setup](#track-a1-linux-conda-install-recommended) in WSL.

### Developer verification

`pytest` is not installed by the base Conda environment. If you want the repo smoke tests:

```bash
pip install -e ".[dev]"
python -m pytest -p no:debugging code/test_smoke.py -v --tb=short -x
```

---

## Track B: Docker

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/)
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) if you want the CUDA/NVIDIA GPU image

### Build

From the repository root:

```bash
docker build -t adifind:gpu -f docker/Dockerfile .
docker build -t adifind:cpu -f docker/Dockerfile.cpu .
```

### Optional bundled model layout

If you want checkpoints baked into the image, place them under `docker/models/` before building:

```text
docker/models/
|- adipocyte/adifind_adipocyte.pth
|- tumor/adifind_tumor.pth
`- tissue/adifind_tissue_guidance.pth
```

Legacy checkpoint filenames are not supported.

### Run

```bash
docker run --rm --gpus all \
    -v /path/to/slides:/data/input:ro \
    -v /path/to/output:/data/output \
    adifind:gpu /data/input/slide.svs \
    --output_dir /data/output --tissue_guidance
```

CPU only:

```bash
docker run --rm \
    -v /path/to/slides:/data/input:ro \
    -v /path/to/output:/data/output \
    adifind:cpu /data/input/slide.svs \
    --output_dir /data/output --tissue_guidance
```

### Compose

```bash
cd docker
docker compose build adifind-gpu
docker compose build adifind-cpu
docker compose run --rm adifind-gpu /data/input/slide.svs --output_dir /data/output --tissue_guidance
docker compose run --rm adifind-cpu /data/input/slide.svs --output_dir /data/output --tissue_guidance
```

### Verification

These validation commands do not require AdiFind model files or Hugging Face access.

```bash
docker run --rm adifind:cpu --help
docker run --rm adifind:gpu --help
docker run --rm --entrypoint python adifind:gpu -c "import openslide; print(openslide.__library_version__)"
docker run --rm --entrypoint python -v /path/to/slides:/data/input:ro adifind:cpu -c "import openslide; slide = openslide.OpenSlide('/data/input/K106942.svs'); print(slide.dimensions); slide.close()"
docker run --rm --entrypoint python -v /path/to/slides:/data/input:ro adifind:gpu -c "import openslide; slide = openslide.OpenSlide('/data/input/K106942.svs'); print(slide.dimensions); slide.close()"
docker run --rm --gpus all \
    -v /path/to/slides:/data/input:ro \
    -v /path/to/output:/data/output \
    adifind:gpu /data/input --output_dir /data/output --tissue_guidance --dry_run
```

Mounted or explicit model directories must contain the canonical filenames only. See [docker/README.md](../docker/README.md) for details.

---

## Track C: Apptainer / Singularity (HPC)

For academic HPC clusters where Docker is not available.

### Build

```bash
apptainer build adifind.sif docker/adifind.def
```

### Run

GPU:

```bash
apptainer run --nv \
    --bind /path/to/slides:/data \
    --bind /path/to/output:/output \
    adifind.sif /data/slide.svs \
    --output_dir /output --tissue_guidance
```

CPU:

```bash
apptainer run \
    --bind /path/to/slides:/data \
    --bind /path/to/output:/output \
    adifind.sif /data/slide.svs \
    --output_dir /output --tissue_guidance --disable_gpu_accel
```

### Shared cache for offline nodes

Run the pre-cache step on a machine with internet access to download the checkpoints.

```bash
export APPTAINERENV_ADIFIND_CACHE_DIR=/shared/project/adifind_models
apptainer exec adifind.sif adifind-download-models
```

On compute nodes, bind the same cache location and reuse it:

```bash
export APPTAINERENV_ADIFIND_CACHE_DIR=/shared/project/adifind_models

apptainer run --nv \
    --bind /shared/project/adifind_models:/shared/project/adifind_models \
    --bind /path/to/slides:/data \
    --bind /path/to/output:/output \
    adifind.sif /data/slide.svs \
    --output_dir /output --tissue_guidance
```

If you set `ADIFIND_*_MODEL_DIR` explicitly inside Apptainer, those directories must contain the canonical `adifind_*` filenames only.

### Verification

These validation commands do not require AdiFind model files or Hugging Face access.

```bash
apptainer run adifind.sif --help
apptainer exec --bind /path/to/slides:/data adifind.sif python -c "import openslide; slide = openslide.OpenSlide('/data/K106942.svs'); print(slide.dimensions); slide.close()"
apptainer run --nv \
    --bind /path/to/slides:/data \
    --bind /path/to/output:/output \
    adifind.sif /data --output_dir /output --tissue_guidance --dry_run
```

---

## Manual Installation (pip)

Use this advanced path if you prefer to manage dependencies yourself, or if Track A fails during the Detectron2 source-build step on Windows.

### Manual Linux pip install

Use this path for a custom Python environment on Linux or WSL. It requires Python 3.9+, Git, and a C++ build toolchain suitable for building Detectron2.

#### 1. Clone the repository

```bash
git clone https://github.com/meidelien/adifind.git
cd adifind
```

#### 2. Create and activate a Python environment

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

#### 3. Install OpenSlide

On Debian or Ubuntu:

```bash
sudo apt-get update
sudo apt-get install openslide-tools libopenslide0
```

Use your distribution's package manager for equivalent OpenSlide packages on other Linux distributions.

#### 4. Install PyTorch

Choose one PyTorch command for your machine. The CUDA 12.8 option was tested
with Python 3.10 on an RTX 5090 in WSL.

```bash
# CUDA 12.8 (RTX 50-series)
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128

# CUDA 12.1
pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8
pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu118

# CPU only
pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cpu
```

#### 5. Install Detectron2 and AdiFind

```bash
python -m pip install 'setuptools>=70.1,<82' 'numpy<2' wheel
python -m pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git@8b61e102e7708427e039ecd9691bf159f4d34e5d'
pip install .
```

For the tested WSL setup, prepend `CUDA_VISIBLE_DEVICES=-1` to the Detectron2
install command. This builds its CPU extensions for that command only. PyTorch
and torchvision still use the GPU for AdiFind inference.

#### 6. Validate the Linux pip install

These validation commands do not require AdiFind model files or Hugging Face access.

```bash
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "import detectron2; print(f'Detectron2 {detectron2.__version__}')"
python -c "import openslide; print(f'OpenSlide {openslide.__library_version__}')"
python -c "import openslide; slide = openslide.OpenSlide('example_data/K106942.svs'); print(slide.dimensions); slide.close()"
adifind --help
python code/main.py example_data/K106942.svs --tissue_guidance --dry_run
```

### Manual Windows pip install

Use this path only if the Windows Conda install fails or if you are managing your own Python environment.

#### 1. Confirm Python

```bash
python --version
```

#### 2. Clone the repository

```cmd
git clone https://github.com/meidelien/adifind.git
cd adifind
```

#### 3. Install OpenSlide

1. Download from the [OpenSlide download page](https://openslide.org/download/)
2. Extract it, for example to `C:\OpenSlide`
3. If needed, set `OPENSLIDE_PATH` before running AdiFind:

```powershell
$env:OPENSLIDE_PATH = "C:\OpenSlide\bin"
```

```cmd
set "OPENSLIDE_PATH=C:\OpenSlide\bin"
```

#### 4. Install PyTorch, Detectron2, and AdiFind

Choose the PyTorch command that matches your CUDA or CPU setup:

```bash
# CUDA 12.1
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118

# CPU only
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cpu
```

Build Detectron2 from source in a Visual Studio Developer Command Prompt with
the selected Python environment active. For a CUDA build, install the CUDA
Toolkit that matches your PyTorch build. The upstream prebuilt packages are for
Linux. See the [Detectron2 installation guide](https://detectron2.readthedocs.io/en/latest/tutorials/install.html).

```cmd
python -m pip install "setuptools>=70.1,<82" "numpy<2" wheel
python -m pip install --no-build-isolation "git+https://github.com/facebookresearch/detectron2.git"
python -m pip install .
```

For development, `pip install -e .` keeps the source editable but does not bundle
the checkpoints. Run `adifind-download-models` afterward to cache all three.

If an older pre-release installation reports version `16.0.0`, install the new
source checkout or wheel explicitly. Version-based package-index upgrades rank
`1.0.1` below `16.0.0` and may otherwise keep the old installation.

### Optional pip dependencies

```bash
pip install "cupy-cuda12x>=12,<14"
pip install slideio
pip install -e ".[notebook]"
```

---

## Model Configuration

Standard wheels include all three canonical checkpoints. An existing model cache takes precedence over bundled checkpoints; local model directories can also override them. If a checkpoint is unavailable, AdiFind downloads it automatically when that model is first needed.

When building a wheel, set `ADIFIND_CACHE_DIR` to reuse existing checkpoints.
Otherwise, the build downloads them into a temporary cache that is removed when
the build completes.

Set only the variables you need for your setup.

### Windows PowerShell

```powershell
$env:ADIFIND_ADIPOCYTE_MODEL_DIR = "C:\path\to\adipocyte"
$env:ADIFIND_TUMOR_MODEL_DIR = "C:\path\to\tumor"
$env:ADIFIND_TISSUE_MODEL_DIR = "C:\path\to\tissue"
$env:ADIFIND_CACHE_DIR = "C:\path\to\cache"
$env:ADIFIND_HF_REPO = "your-org/your-model-repo"
```

### Windows `cmd.exe`

```cmd
set "ADIFIND_ADIPOCYTE_MODEL_DIR=C:\path\to\adipocyte"
set "ADIFIND_TUMOR_MODEL_DIR=C:\path\to\tumor"
set "ADIFIND_TISSUE_MODEL_DIR=C:\path\to\tissue"
set "ADIFIND_CACHE_DIR=C:\path\to\cache"
set "ADIFIND_HF_REPO=your-org/your-model-repo"
```

### Linux

```bash
export ADIFIND_ADIPOCYTE_MODEL_DIR=/path/to/adipocyte
export ADIFIND_TUMOR_MODEL_DIR=/path/to/tumor
export ADIFIND_TISSUE_MODEL_DIR=/path/to/tissue
export ADIFIND_CACHE_DIR=/path/to/cache
export ADIFIND_HF_REPO=your-org/your-model-repo
```

Each directory must contain the canonical filename for that model:

- adipocyte: `adifind_adipocyte.pth`
- tumor: `adifind_tumor.pth`
- tissue guidance: `adifind_tissue_guidance.pth`

Legacy checkpoint filenames are not supported.

---

## Troubleshooting

### OpenSlide not found (Windows)

Symptom: `ImportError: OpenSlide library not found` or `DLL load failed`

1. Download OpenSlide from the [OpenSlide download page](https://openslide.org/download/)
2. Extract it to `C:\OpenSlide`, or note the folder that contains the `bin` directory with the DLLs.
3. Set `OPENSLIDE_PATH` for your current shell session:

```powershell
$env:OPENSLIDE_PATH = "C:\OpenSlide\bin"
```

```cmd
set "OPENSLIDE_PATH=C:\OpenSlide\bin"
```

4. If your environment is still missing the Python bindings, install them:

```bash
conda install -c conda-forge openslide-python
```

5. Restart your terminal or IDE session and rerun:

```bash
python -c "import openslide; print(openslide.__library_version__)"
```

### GPU Docker OpenSlide build conflicts

The GPU Docker and Apptainer images intentionally avoid Conda OpenSlide packages inside the `pytorch/pytorch` base image. They use pip-installed `openslide-bin` instead, which avoids the base-image Conda solver conflicts while still providing OpenSlide at runtime.

### CUDA out of memory

```bash
adifind slide.svs --batch_size 2
adifind slide.svs --low_memory --memmap_mask
```

### Detectron2 build errors on Windows

`environment.yml` currently installs Detectron2 from Git, so Windows source builds require both [Git for Windows](https://git-scm.com/download/win) and a working Visual Studio C++ toolchain.

If `conda env create -f environment.yml` fails during that step:

1. Confirm that [Git for Windows](https://git-scm.com/download/win) is installed and available on `PATH`.
2. Confirm that [Visual Studio 2022 Build Tools](https://visualstudio.microsoft.com/downloads/), or Visual Studio with [Desktop development with C++](https://visualstudio.microsoft.com/vs/cplusplus/), is installed.
3. Retry the Conda environment creation.
4. If the build still fails, see [Detectron2 troubleshooting](troubleshooting.md#detectron2-build-fails-windows).

### Missing `pkg_resources`

If an existing install fails with `ModuleNotFoundError: No module named 'pkg_resources'`, install a compatible setuptools version:

```bash
python -m pip install "setuptools<82"
```

This is a Detectron2 compatibility issue with recent setuptools releases, not a model-weights or slide-format issue. New installs from the provided environment and container files already include this guard.

### Model download fails (network, proxy, or repository access)

The standard installers pre-download all three checkpoints; retry a download with:

```bash
adifind-download-models
```

If the download still fails, check internet, proxy, firewall, and repository settings. Local canonical checkpoint directories can also be selected with `ADIFIND_*_MODEL_DIR`.

Required canonical filenames:

- `adifind_adipocyte.pth`
- `adifind_tumor.pth`
- `adifind_tissue_guidance.pth`

Legacy checkpoint filenames are not supported. For shell-specific examples, use the commands in [Model Configuration](#model-configuration). For additional background, see [Configuration](configuration.md#openslide-on-windows) and [Troubleshooting](troubleshooting.md).
