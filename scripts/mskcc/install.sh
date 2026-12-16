#!/bin/bash
#SBATCH --job-name=relion-fast-install
#SBATCH --partition=gpushort,gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=install.log
#
# Install RELION (fast branch) on the MSKCC cluster, with everything it needs inside the RELION directory:
#   conda-env/   RELION's python environment (environment.yml: Blush, ModelAngelo, DynaMight, class ranker, ...)
#   torch-home/  model weights of these programs
#   topaz/       Topaz v0.3.21 from GitHub (for scripts/relion_python_topaz_github)
#   ctffind/     CTFFIND 4.1.14 (Linux binary from the Grigorieff lab)
#   build/       RELION itself
#
# Run it from the RELION directory (the git clone), as a SLURM job or directly in an interactive session on a GPU
# node (the CUDA compiler is only installed on the GPU nodes):
#     sbatch scripts/mskcc/install.sh          (log in install.log)
#     bash scripts/mskcc/install.sh
# It needs about 30-60 min and 25 GB of disk space, and internet access. Run it again to resume after a failure,
# or to rebuild after git pull (steps that are done are skipped).
set -eo pipefail

ROOT=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
cd "$ROOT"
if [ ! -f scripts/mskcc/install.sh ] || [ ! -f environment.yml ]; then
	echo "Run this from the RELION directory (where environment.yml is), e.g.: sbatch scripts/mskcc/install.sh" >&2
	exit 1
fi
NPROC=${SLURM_CPUS_PER_TASK:-8}
echo "=== Installing RELION in $ROOT on $(hostname -s) with $NPROC cores, $(date)"

source /etc/profile.d/modules.sh 2> /dev/null || true
module load gcc cuda openmpi miniforge3
if ! command -v nvcc > /dev/null 2>&1; then
	echo "The CUDA compiler (nvcc) was not found: run this on a GPU node (sbatch scripts/mskcc/install.sh does)." >&2
	exit 1
fi

# Downloads of conda and pip go here rather than to your home directory (they are several GB)
export CONDA_PKGS_DIRS=$ROOT/.conda-pkgs
export PIP_CACHE_DIR=$ROOT/.pip-cache

# 1. Python environment
if [ ! -x conda-env/bin/python ] || [ ! -f conda-env/.relion-env-complete ]; then
	echo "=== 1/5 Creating the python environment in conda-env/ (20-40 min) ..."
	rm -rf conda-env
	conda env create -f environment.yml -p "$ROOT/conda-env"
	touch conda-env/.relion-env-complete
	rm -rf "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR"
else
	echo "=== 1/5 Python environment conda-env/ exists"
fi

# 2. Topaz v0.3.21 as released on GitHub
if [ ! -d topaz/topaz ]; then
	echo "=== 2/5 Topaz v0.3.21 from GitHub into topaz/ ..."
	rm -rf topaz
	git clone -q --branch v0.3.21 --depth 1 https://github.com/tbepler/topaz.git topaz
else
	echo "=== 2/5 Topaz checkout topaz/ exists"
fi
# Topaz 0.3.21 also needs h5py, which RELION's environment (with its older Topaz fork) does not include
if ! conda-env/bin/python -c "import h5py" > /dev/null 2>&1; then
	echo "=== 2/5 Adding h5py (needed by Topaz 0.3.21) to conda-env/ ..."
	conda-env/bin/python -m pip install -q "h5py>=3.7.0" "numpy==$(conda-env/bin/python -c 'import numpy; print(numpy.__version__)')"
fi

# 3. CTFFIND 4.1.14 (Linux binary)
if [ ! -x ctffind/bin/ctffind ]; then
	echo "=== 3/5 CTFFIND 4.1.14 into ctffind/ ..."
	mkdir -p ctffind
	curl -sSL --retry 3 -o ctffind/ctffind-4.1.14-linux64.tar.gz \
		"https://grigoriefflab.umassmed.edu/system/tdf/ctffind-4.1.14-linux64.tar.gz?file=1&type=page&id=26"
	if [ "$(md5sum < ctffind/ctffind-4.1.14-linux64.tar.gz | cut -d' ' -f1)" != 8f7125fa51e33ff787aec12671f5ee7e ]; then
		echo "The CTFFIND download is not the expected file: download ctffind-4.1.14-linux64.tar.gz from" >&2
		echo "https://grigoriefflab.umassmed.edu/ctf_estimation_ctffind_ctftilt and unpack it in $ROOT/ctffind" >&2
		exit 1
	fi
	tar xzf ctffind/ctffind-4.1.14-linux64.tar.gz -C ctffind
else
	echo "=== 3/5 CTFFIND ctffind/bin/ctffind exists"
fi

# 4. Configure (also downloads the model weights into torch-home/). The compilers of the gcc module are given
# explicitly: cmake would otherwise take the system's older /usr/bin/cc.
mkdir -p torch-home build
cd build
# A cache from an earlier attempt with other compilers (e.g. the old install.sh, which took /usr/bin/cc) makes
# cmake delete it and configure again without the -D options below (CUDA_ARCH, PYTHON_EXE_PATH...): start afresh.
if [ -f CMakeCache.txt ] && ! grep -qx "CMAKE_CXX_COMPILER:[A-Z]*=$(command -v g++)" CMakeCache.txt; then
	echo "=== Removing the cmake cache of an earlier attempt with other compilers"
	rm -rf CMakeCache.txt CMakeFiles
fi
echo "=== 4/5 Configuring the build (cmake) ..."
cmake .. -DCMAKE_C_COMPILER="$(command -v gcc)" -DCMAKE_CXX_COMPILER="$(command -v g++)" \
	-DCMAKE_BUILD_TYPE=Release -DCUDA=ON -DCUDA_ARCH=80 -DGUI=ON \
	-DPYTHON_EXE_PATH="$ROOT/conda-env/bin/python" -DTORCH_HOME_PATH="$ROOT/torch-home"
if ! grep -q -- "-D_CUDA_ENABLED" src/apps/CMakeFiles/relion_lib.dir/flags.make; then
	echo "cmake did not enable CUDA (see the cmake messages above)." >&2
	exit 1
fi

# 5. Compile
echo "=== 5/5 Compiling (10-20 min) ..."
make -j "$NPROC"

echo
echo "=== Done, $(date). Add this line to your ~/.bashrc (and remove other RELION set-ups from it):"
echo "source $ROOT/scripts/mskcc/relion_env.sh"
