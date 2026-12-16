# RELION on the MSKCC SLURM cluster: binaries and GUI defaults. Add to ~/.bashrc:
#     source <RELION directory>/scripts/mskcc/relion_env.sh
# To change a setting, export it again after that line in ~/.bashrc (see README_MSKCC.md).
#
# Every job type gets resources that suit it, so that a job can usually be submitted without changing the Running
# tab. Values chosen from benchmarks of the fast binaries (December 2026, see README_fast.md in the RELION source).
#
# How the defaults work (RELION GUI of this build):
#   RELION_<SETTING>             default for all job types
#   RELION_<SETTING>_<JOBTYPE>   default for one job type; JOBTYPE is one of
#       IMPORT MOTIONCORR CTFFIND MANUALPICK AUTOPICK EXTRACT CLASSSELECT CLASS2D INIMODEL CLASS3D REFINE3D
#       MULTIBODY MASKCREATE JOINSTAR SUBTRACT POST RESMAP (= LocalRes) MOTIONREFINE (= Polish) CTFREFINE
#       DYNAMIGHT MODELANGELO EXTERNAL TOMO_...
#   SETTING: QSUB_NRMPI, QSUB_NRTHREADS, QSUB_NRGPU, QSUB_NRARRAY, QUEUE_USE, QUEUE_NAME, QSUB_COMMAND,
#            QSUB_TEMPLATE, QSUB_EXTRA1_DEFAULT (memory), QSUB_EXTRA2_DEFAULT (wall time)
#   RELION_OPTION_<variable>[_<JOBTYPE>]   default of any other job option; <variable> is the name used in the
#            job.star files of jobs (_rlnJobOptionVariable), e.g. use_gpu, nr_pool, do_preread_images
# Settings that were saved with "Job actions > Save job settings" in a project take precedence.

# ---- Software -----------------------------------------------------------------------------------------------
# Everything is in the RELION directory this file belongs to (scripts/mskcc/install.sh puts it there):
#   build/bin   RELION            ctffind/bin/ctffind   CTFFIND 4.1.14         topaz/   Topaz v0.3.21 from GitHub
# The python environment and the model weights (Blush, ModelAngelo, ...) are those given to cmake when RELION was built.
RELION_MSKCC_HOME=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export RELION_MSKCC_HOME
export PATH=$RELION_MSKCC_HOME/build/bin:$PATH
module load gcc cuda openmpi > /dev/null 2>&1   # (the binaries also run without these, e.g. on CPU-only nodes)
export RELION_CTFFIND_EXECUTABLE=$RELION_MSKCC_HOME/ctffind/bin/ctffind

# Topaz (picking and training): Topaz as released on GitHub, run with RELION's python environment
export RELION_OPTION_fn_topaz_exe=$RELION_MSKCC_HOME/scripts/relion_python_topaz_github

# Fast binaries (relion_refine_fast, relion_run_motioncorr_fast) and GPUs where RELION can use them
export RELION_USE_FAST_REFINE=true
export RELION_USE_FAST_MOTIONCORR=true
export RELION_OPTION_use_gpu_CLASS2D=Yes
export RELION_OPTION_use_gpu_INIMODEL=Yes
export RELION_OPTION_use_gpu_CLASS3D=Yes
export RELION_OPTION_use_gpu_REFINE3D=Yes
export RELION_OPTION_use_gpu_MULTIBODY=Yes

# ---- Queue: one SLURM template for all jobs ------------------------------------------------------------------
export RELION_QUEUE_USE=true
export RELION_QSUB_COMMAND=sbatch
export RELION_QSUB_TEMPLATE=$RELION_MSKCC_HOME/scripts/relion_slurm.sh

# Partition "auto": gpu for jobs that use GPUs (with the options chosen), cpu for the others; for wall times up
# to 2 h also the short partitions (jobs there usually start much sooner)
export RELION_QUEUE_NAME=auto
export RELION_QUEUE_AUTO_GPU=gpu
export RELION_QUEUE_AUTO_CPU=cpu
export RELION_QUEUE_AUTO_GPU_SHORT=gpushort,gpu
export RELION_QUEUE_AUTO_CPU_SHORT=cpushort,cpu
export RELION_QUEUE_AUTO_SHORT_TIME=2:00:00

# Extra fields of the Running tab: XXXextra1XXX = memory, XXXextra2XXX = wall time
export RELION_QSUB_EXTRA_COUNT=2
export RELION_QSUB_EXTRA1="Memory (e.g. 64G):"
export RELION_QSUB_EXTRA1_HELP="Memory for the job (SLURM --mem), e.g. 64G. For SLURM arrays: per array task."
export RELION_QSUB_EXTRA2="Wall time (e.g. 12:00:00):"
export RELION_QSUB_EXTRA2_HELP="Maximum run time (SLURM --time), e.g. 2:00:00 or 1-00:00:00 (1 day). With the queue name 'auto', jobs of up to 2 h may also run in the short partitions, where they usually start sooner. For SLURM arrays: per array task."

# Global defaults (job types not listed below)
export RELION_QSUB_NRMPI=1
export RELION_QSUB_NRTHREADS=8
export RELION_QSUB_NRGPU=1
export RELION_QSUB_EXTRA1_DEFAULT=32G
export RELION_QSUB_EXTRA2_DEFAULT=12:00:00

# ---- Per job type ---------------------------------------------------------------------------------------------
# GPU nodes have 4 GPUs and 56-64 cores (or 8 GPUs and 64-128 cores), so 1 GPU + up to 14 cores + up to 240 GB
# lets four jobs share a node.

# Motion correction: relion_run_motioncorr_fast, 4 SLURM array tasks (each 1 GPU, 12 cores; one node each).
# Reading the movies is the limit (about 1.3 GB/s per node): 0.44 s per Falcon 4i EER movie per task on H100/H200,
# 0.7 s on A40, so 4 tasks x 2 h is enough for about 40,000 movies. Increase the tasks for more.
export RELION_QSUB_NRMPI_MOTIONCORR=1
export RELION_QSUB_NRTHREADS_MOTIONCORR=12
export RELION_QSUB_NRARRAY_MOTIONCORR=4
export RELION_QSUB_EXTRA1_DEFAULT_MOTIONCORR=48G
export RELION_QSUB_EXTRA2_DEFAULT_MOTIONCORR=2:00:00

# CTF estimation (CPU; power spectra from motion correction): 2 array tasks x 16 MPI processes (cpushort);
# measured: 150 micrographs in 14 s per task
export RELION_QSUB_NRMPI_CTFFIND=16
export RELION_QSUB_NRARRAY_CTFFIND=2
export RELION_QSUB_EXTRA1_DEFAULT_CTFFIND=32G
export RELION_QSUB_EXTRA2_DEFAULT_CTFFIND=1:00:00

# Auto-picking: topaz / template matching on 1 GPU, LoG on CPU (chosen from the options). 4 array tasks x 4 MPI
# processes sharing the GPU of each task (topaz picking: about 0.25 s per micrograph per task on an L40S, i.e.
# 10,000 micrographs in about 11 min with 4 tasks). Topaz training always runs as one job.
# Topaz: as released on GitHub (v0.3.21, unmodified), with RELION's python environment and a compiled version of its
# non-maximum suppression (identical picks, 8x faster; RELION_TOPAZ_FAST_NMS=0 to switch it off).
export RELION_QSUB_NRMPI_AUTOPICK=4
export RELION_QSUB_NRTHREADS_AUTOPICK=1
export RELION_QSUB_NRARRAY_AUTOPICK=4
export RELION_QSUB_EXTRA1_DEFAULT_AUTOPICK=64G
export RELION_QSUB_EXTRA2_DEFAULT_AUTOPICK=2:00:00

# Particle extraction (CPU, file I/O): 4 array tasks x 16 MPI processes (cpushort)
export RELION_QSUB_NRMPI_EXTRACT=16
export RELION_QSUB_NRARRAY_EXTRACT=4
export RELION_QSUB_EXTRA1_DEFAULT_EXTRACT=64G
export RELION_QSUB_EXTRA2_DEFAULT_EXTRACT=2:00:00

# 2D classification: VDAM (the default algorithm) does not run with MPI: 1 process x 12 threads, 1 GPU.
# The EM algorithm can use MPI (e.g. 3 MPI x 5 threads); set it on the Running tab.
export RELION_QSUB_NRMPI_CLASS2D=1
export RELION_QSUB_NRTHREADS_CLASS2D=12
export RELION_QSUB_EXTRA1_DEFAULT_CLASS2D=64G
export RELION_QSUB_EXTRA2_DEFAULT_CLASS2D=12:00:00

# Initial model (VDAM, no MPI)
export RELION_QSUB_NRMPI_INIMODEL=1
export RELION_QSUB_NRTHREADS_INIMODEL=12
export RELION_QSUB_EXTRA1_DEFAULT_INIMODEL=64G
export RELION_QSUB_EXTRA2_DEFAULT_INIMODEL=12:00:00

# 3D classification and refinement: relion_refine_fast_mpi, 3 MPI (leader + 2 workers sharing 1 GPU) x 5 threads
export RELION_QSUB_NRMPI_CLASS3D=3
export RELION_QSUB_NRTHREADS_CLASS3D=5
export RELION_QSUB_EXTRA1_DEFAULT_CLASS3D=128G
export RELION_QSUB_EXTRA2_DEFAULT_CLASS3D=1-00:00:00
export RELION_QSUB_NRMPI_REFINE3D=3
export RELION_QSUB_NRTHREADS_REFINE3D=5
export RELION_QSUB_EXTRA1_DEFAULT_REFINE3D=128G
export RELION_QSUB_EXTRA2_DEFAULT_REFINE3D=1-00:00:00
export RELION_QSUB_NRMPI_MULTIBODY=3
export RELION_QSUB_NRTHREADS_MULTIBODY=5
export RELION_QSUB_EXTRA1_DEFAULT_MULTIBODY=128G
export RELION_QSUB_EXTRA2_DEFAULT_MULTIBODY=2-00:00:00

# Bayesian polishing (CPU, one node; see README_fast.md). 6 MPI x 8 threads: 240 K3 movies (40 frames, 4092 x 5760)
# in 166 s, 39 GB. Each MPI process needs about 1.5 x one movie in 32-bit floats (frames x width x height x 4 bytes)
# plus 0.1 GB per thread: about 6.5 GB for these movies; more processes do not make it faster.
export RELION_QSUB_NRMPI_MOTIONREFINE=6
export RELION_QSUB_NRTHREADS_MOTIONREFINE=8
export RELION_QSUB_EXTRA1_DEFAULT_MOTIONREFINE=96G
export RELION_QSUB_EXTRA2_DEFAULT_MOTIONREFINE=12:00:00

# CTF refinement (CPU; not benchmarked here)
export RELION_QSUB_NRMPI_CTFREFINE=3
export RELION_QSUB_NRTHREADS_CTFREFINE=12
export RELION_QSUB_EXTRA1_DEFAULT_CTFREFINE=64G
export RELION_QSUB_EXTRA2_DEFAULT_CTFREFINE=12:00:00

# Particle subtraction, local resolution (CPU)
export RELION_QSUB_NRMPI_SUBTRACT=8
export RELION_QSUB_EXTRA1_DEFAULT_SUBTRACT=64G
export RELION_QSUB_EXTRA2_DEFAULT_SUBTRACT=4:00:00
export RELION_QSUB_NRMPI_RESMAP=8
export RELION_QSUB_EXTRA2_DEFAULT_RESMAP=4:00:00

# DynaMight, ModelAngelo (1 GPU)
export RELION_QSUB_NRTHREADS_DYNAMIGHT=8
export RELION_QSUB_EXTRA1_DEFAULT_DYNAMIGHT=64G
export RELION_QSUB_EXTRA2_DEFAULT_DYNAMIGHT=1-00:00:00
export RELION_QSUB_EXTRA1_DEFAULT_MODELANGELO=64G
export RELION_QSUB_EXTRA2_DEFAULT_MODELANGELO=12:00:00

# Quick jobs run directly (where the GUI runs)
export RELION_QUEUE_USE_IMPORT=false
export RELION_QUEUE_USE_MANUALPICK=false
export RELION_QUEUE_USE_CLASSSELECT=false
export RELION_QUEUE_USE_JOINSTAR=false
export RELION_QUEUE_USE_MASKCREATE=false
export RELION_QSUB_NRTHREADS_MASKCREATE=4
export RELION_QUEUE_USE_POST=false
