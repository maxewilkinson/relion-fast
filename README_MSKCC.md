# RELION (fast branch) on the MSKCC cluster

A RELION 5.1 development version (3dem/relion master of December 2026) with faster GPU programs and a set-up for our
SLURM cluster, so that jobs can be submitted from the GUI with sensible resources without editing the Running tab.
Experimental: please check your results as usual, and report problems.

What is different from standard RELION 5 (details, benchmarks and validation in [README_fast.md](README_fast.md)):

| | standard RELION 5 | this version |
|---|---|---|
| 3D auto-refine / 3D classification / 2D classification | `relion_refine(_mpi)` | `relion_refine_fast(_mpi)`: same algorithm, results and files; about 5-10x faster on one GPU (e.g. 3D refine of 154k particles 6.1 h -> 31 min, 2D classification 65 min -> 10 min) |
| Motion correction (RELION's own) | CPU, about 6 s per Falcon 4i EER movie | GPU, 0.3-0.7 s per movie, and over several nodes as a SLURM array (8000 movies in about 15 min on 4 nodes) |
| CTF estimation, picking, extraction | one job on one node | optionally a SLURM array over several nodes |
| Topaz picking | one Topaz start per micrograph (about 5 s each) | batches of 100 micrographs; Topaz from GitHub with a compiled non-maximum suppression; same picks, about 20x faster |
| Particle extraction | at most 8 useful MPI processes, slow on network disks | about 2x faster per process, up to 64 processes |
| GUI on nodes without GPUs | fails (`libcudart.so.12: cannot open shared object file`) | works, as do all CPU programs (CUDA runtime bundled) |
| Running tab | your own settings each time | defaults per job type; queue `auto` picks gpu/cpu and the short partitions |

The standard programs (`relion_refine`, `relion_run_motioncorr`, ...) are still there and unchanged apart from bug
fixes; the GUI uses the fast ones only when the corresponding option is Yes.

## Installation

### If you can read `/usersoftware/wilkinm`

Use the shared installation: add one line to your `~/.bashrc`, and remove other RELION set-ups from it (e.g.
`module load relion`, other `relion_env.sh` files or RELION directories on your `PATH`):

```bash
source /usersoftware/wilkinm/RELION/claudeopti2/scripts/mskcc/relion_env.sh
```

### Everyone else: your own installation

One script installs everything into one directory: RELION, its python environment (Blush, ModelAngelo, DynaMight,
...) and model weights, Topaz and CTFFIND. It needs internet access, about 1 hour and 25 GB of disk space. Use a
lab or project directory, not your home directory (its quota is small).

```bash
cd /path/to/your/software                       # any directory with 25 GB free
git clone -b fast-refine https://github.com/maxewilkinson/relion-fast.git
cd relion-fast
sbatch scripts/mskcc/install.sh                 # runs on a GPU node; progress in install.log
```

When `install.log` ends with `=== Done`, add the line it prints to your `~/.bashrc` (and remove other RELION
set-ups from it):

```bash
source /path/to/your/software/relion-fast/scripts/mskcc/relion_env.sh
```

To update later: `git pull` in that directory and `sbatch scripts/mskcc/install.sh` again (it only rebuilds RELION).
If the script stops with an error, fix the cause (see `install.log`) and run it again; it continues where it stopped.
`bash scripts/mskcc/install.sh` runs it without SLURM, in an interactive session on a GPU node (the CUDA compiler
is only installed on the GPU nodes).

What the script puts into the directory:

| | |
|---|---|
| `conda-env/` | RELION's python environment, created from `environment.yml` with conda (module `miniforge3`) |
| `torch-home/` | model weights of Blush, ModelAngelo, the class ranker etc. (downloaded while configuring the build) |
| `topaz/` | Topaz v0.3.21 from GitHub (`git clone --branch v0.3.21 https://github.com/tbepler/topaz.git`) |
| `ctffind/` | CTFFIND 4.1.14, the Linux binary from the [Grigorieff lab](https://grigoriefflab.umassmed.edu/ctf_estimation_ctffind_ctftilt) |
| `build/` | RELION, compiled with `module load gcc cuda openmpi` and `cmake .. -DCMAKE_BUILD_TYPE=Release -DCUDA=ON -DCUDA_ARCH=80 -DGUI=ON -DPYTHON_EXE_PATH=<conda-env>/bin/python -DTORCH_HOME_PATH=<torch-home>` |

`build/lib/cuda` contains the CUDA runtime libraries (about 830 MB), so that RELION also runs on nodes without CUDA
(`-DBUNDLE_CUDA_RUNTIME=OFF` leaves them out). CUDA_ARCH=80 code runs on all our GPUs (A40, A100, L40S, H100, H200).

## Getting started

Log in again (or `source ~/.bashrc`), go to your project directory, and start `relion`. This works on any node,
also on CPU-only interactive nodes. Check: `which relion` shows `.../build/bin/relion` of the installation.

Jobs are submitted to SLURM by default with the resources of the Running tab, which are preset per job type
(e.g. 3D refinement: 3 MPI processes x 5 threads, 1 GPU, 128 GB, 1 day). Change them on the Running tab when you
need to; settings saved with *Job actions > Save job settings* in a project still take precedence.

To change a default for yourself, set it again in your `~/.bashrc` after the `source` line, e.g.
`export RELION_QSUB_EXTRA2_DEFAULT_REFINE3D=2-00:00:00`. The comments in `scripts/mskcc/relion_env.sh` explain all
settings.

## Using it

* **Queue name `auto`** (default): GPU jobs go to `gpu`, CPU jobs to `cpu`; jobs with a wall time of at most 2 h may
  also run in `gpushort` / `cpushort`, where they usually start much sooner. You can still type a partition name.
* **Memory and wall time** are fields on the Running tab (per array task for arrays). Jobs that exceed them are
  stopped by SLURM; the job is then marked as failed in the GUI, and `run.err` says why (`sacct -j <jobid>` too).
* **Number of GPUs** (Running tab): 0 for jobs that do not use GPUs with the options chosen.
* **SLURM arrays** (Motion correction, CTF estimation, Auto-picking, Particle extraction; Running tab, *Number of
  SLURM array tasks*): the job runs as n independent tasks, typically on n nodes, each with the resources of the
  Running tab, and each processing its part of the micrographs. The last task to finish writes the output STAR
  files and `logfile.pdf`. If a task fails or runs out of time, the job is marked as failed; *Continue* divides
  what is missing evenly over the tasks again. Topaz training always runs as one job.
* **Fast refinement**: Compute tab, *Use fast refine binary?* (Yes by default). Iterations that the fast code does
  not support (e.g. multi-body, helical, CPU-only) automatically use the standard code. The output files and their
  meaning are the same as with standard RELION.
* **Fast motion correction**: Motion tab, *Use fast GPU motion correction?* (Yes by default; needs *Use RELION's own
  implementation* = Yes). Movies can be read directly from the microscope storage.
* **Topaz**: the default *Topaz executable* is `scripts/relion_python_topaz_github`, which runs Topaz v0.3.21 from
  GitHub (the unmodified checkout in `topaz/` of the installation) with RELION's python environment. The first line
  of its log output says which Topaz it used. To use another Topaz, change the *Topaz executable* field (or set
  `RELION_OPTION_fn_topaz_exe` in your `~/.bashrc`).
* **Command line**: all programs are on your `PATH`; `relion_refine_fast_mpi` etc. take the same arguments as the
  standard programs. Arrays: `sbatch --array=0-3 ... <program> ... --slurm_array`.

Defaults per job type (from `scripts/mskcc/relion_env.sh`):

| job | MPI x threads | GPUs | memory | wall time | array tasks |
|---|---|---|---|---|---|
| Motion correction | 1 x 12 | 1 per task | 48G | 2:00:00 | 4 |
| CTF estimation | 16 x 1 | - | 32G | 1:00:00 | 2 |
| Auto-picking (Topaz, templates; LoG on CPU) | 4 x 1 | 1 per task | 64G | 2:00:00 | 4 |
| Particle extraction | 16 x 1 | - | 64G | 2:00:00 | 4 |
| 2D classification (VDAM), Initial model | 1 x 12 | 1 | 64G | 12:00:00 | - |
| 3D classification, 3D auto-refine | 3 x 5 | 1 | 128G | 1-00:00:00 | - |

For datasets much larger than about 10,000 micrographs, raise the number of array tasks (or the wall time).

## Troubleshooting

| problem | what to do |
|---|---|
| A job is "running" in the GUI but not in `squeue` | It was stopped without RELION noticing (rare with this template). Look at `run.err`; mark it as failed (*Job actions*) and continue it. |
| Job failed after the wall time | Increase the wall time or the number of array tasks; *Continue* the job. |
| Differences to an old result in the fast refinement | Set *Use fast refine binary?* = No to run the standard code, and please report it. |
| Topaz problem | `RELION_TOPAZ_FAST_NMS=0` runs Topaz without the compiled step; `RELION_TOPAZ_BATCH=1` runs it once per micrograph as in standard RELION. |
| Extraction problem | `RELION_EXTRACT_LOCAL_STAGING=0` writes the particle stacks directly, as in standard RELION. |

## Files

* `README_fast.md`: how the fast programs work, benchmarks, validation, environment variables.
* `scripts/mskcc/install.sh`: installation (see above).
* `scripts/mskcc/relion_env.sh`: environment and GUI defaults for this cluster.
* `scripts/relion_slurm.sh`: the SLURM submission template used for all job types.
* `scripts/relion_python_topaz_github`, `scripts/relion_topaz_fast_nms.py`: Topaz wrapper.
