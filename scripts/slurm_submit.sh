#!/bin/bash
#SBATCH --job-name=relion
#SBATCH --partition=XXXqueueXXX
#SBATCH --ntasks=XXXmpinodesXXX
#SBATCH --cpus-per-task=XXXthreadsXXX
#SBATCH --nodes=1
#SBATCH --mem=XXXextra1XXX
#SBATCH --time=XXXextra2XXX
#SBATCH --output=XXXoutfileXXX
#SBATCH --error=XXXerrfileXXX
#SBATCH --open-mode=append

# ============================================================================
# RELION SLURM submission template (universal CPU/GPU)
# ============================================================================
# Auto-computes --nodes and --gres from the "Number of GPUs" field.
# Requires: RELION_QSUB_COMMAND=bash (NOT sbatch)
#
# GUI replacement variables:
#   XXXqueueXXX       — partition (recommend "cpu,gpu" for auto-selection)
#   XXXmpinodesXXX    — number of MPI ranks
#   XXXthreadsXXX     — threads per MPI rank
#   XXXcommandXXX     — the full relion command line
#   XXXextra1XXX      — memory per node (e.g. "64G")
#   XXXextra2XXX      — wall time (e.g. "48:00:00")
#   XXXextra3XXX      — number of GPUs (0 or blank for CPU jobs)
#
# Environment setup (add to ~/.bashrc or cluster profile):
#
#   export RELION_QSUB_COMMAND=bash
#   export RELION_QUEUE_NAME="cpu,gpu"
#   export RELION_QSUB_EXTRA_COUNT=3
#   export RELION_QSUB_EXTRA1="Memory per node"
#   export RELION_QSUB_EXTRA1_DEFAULT="64G"
#   export RELION_QSUB_EXTRA2="Wall time"
#   export RELION_QSUB_EXTRA2_DEFAULT="48:00:00"
#   export RELION_QSUB_EXTRA3="Number of GPUs"
#   export RELION_QSUB_EXTRA3_DEFAULT="0"
#
# Allocates 1 GPU per node to avoid NUMA performance issues.
# With --partition=cpu,gpu, SLURM auto-selects the right partition.
#
# Recommended configs for relion_refine (3 MPI minimum):
#   1 GPU:  MPI=3, Threads=6, GPUs=1
#   2 GPU:  MPI=3, Threads=6, GPUs=2
# ============================================================================

# ---- Auto-submit: compute node/GPU allocation from GPU count ----
# When RELION calls this via "bash script.sh", we resubmit via sbatch
# with the right --nodes and --gres flags. The #SBATCH directives above
# provide the base allocation; command-line args override --nodes.
#
# Use RELION_SUBMITTED sentinel (not $SLURM_JOB_ID) so this works correctly
# when the GUI is launched from inside an interactive SLURM session —
# otherwise the script would treat the interactive allocation as "already
# submitted" and run the job in the user's interactive shell.
if [ -z "$RELION_SUBMITTED" ]; then
    NGPU=XXXextra3XXX
    NGPU=${NGPU:-0}
    if [ "$NGPU" -gt 0 ] 2>/dev/null; then
        exec sbatch --export=ALL,RELION_SUBMITTED=1 --nodes="$NGPU" --gres=gpu:1 --partition=gpu --distribution=cyclic "$0"
    else
        exec sbatch --export=ALL,RELION_SUBMITTED=1 --partition=cpu "$0"
    fi
fi

# ---- Job execution ----

echo "=========================================="
echo "SLURM_JOB_ID:    ${SLURM_JOB_ID}"
echo "SLURM_JOB_NAME:  ${SLURM_JOB_NAME}"
echo "SLURM_PARTITION:  ${SLURM_JOB_PARTITION}"
echo "SLURM_NTASKS:     ${SLURM_NTASKS}"
echo "SLURM_CPUS/TASK:  ${SLURM_CPUS_PER_TASK}"
echo "SLURM_NODELIST:   ${SLURM_NODELIST}"
echo "SLURM_GPUS:       ${SLURM_GPUS:-none}"
echo "SLURM_MEM:        ${SLURM_MEM_PER_NODE}"
echo "Working dir:      $(pwd)"
echo "Date:             $(date)"
if command -v nvidia-smi &>/dev/null && nvidia-smi &>/dev/null; then
    echo "------------------------------------------"
    # Report GPUs on all nodes in the allocation
    srun --overlap --ntasks-per-node=1 --ntasks="$SLURM_NNODES" \
        bash -c 'echo "$(hostname): $(nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null | paste -sd", ")"' \
        2>/dev/null || nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
fi
echo "=========================================="

# Load modules
module load cuda openmpi gcc

# Force OpenMPI's TCP BTL to use the InfiniBand (IPoIB) subnet for cross-node
# traffic. Without this, OpenMPI may pick the slow ethernet bond (10.247.112.0/20)
# which has intermittent connect failures between certain node pairs.
# Specifying by subnet (CIDR) rather than interface name (e.g. "ib0") is portable
# across node generations that may name the IB interface differently.
# Single-node jobs use vader/shmem and are unaffected by this setting.
export OMPI_MCA_btl_tcp_if_include=10.247.160.0/19


# Pin threads to cores for MPI jobs, but not single-task jobs (e.g. topaz)
# which manage their own thread pinning
if [ "XXXmpinodesXXX" -gt 1 ]; then
    # NB: OMP_PROC_BIND must NOT be TRUE -- see slurm_submit_baserelion.sh.
    # It pins thread 0 of every rank to the first CPU of the rank's mask, which
    # collides with RELION's busy-polling MPI leader and starves the follower's
    # serial image-read loop (measured 25x slowdown).
    export OMP_PROC_BIND=FALSE
    export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
fi

START_TIME=$SECONDS

if [ "XXXmpinodesXXX" -gt 1 ]; then
    mpirun -n XXXmpinodesXXX --bind-to none --mca mpi_yield_when_idle 1 XXXcommandXXX
else
    XXXcommandXXX
fi

ELAPSED=$(( SECONDS - START_TIME ))
echo "=========================================="
echo "Finished: $(date)"
echo "Wall time: $(( ELAPSED / 3600 ))h $(( (ELAPSED % 3600) / 60 ))m $(( ELAPSED % 60 ))s (${ELAPSED}s total)"
echo "=========================================="
