#!/bin/bash
#SBATCH --job-name=relion
#SBATCH --partition=XXXqueueXXX
#SBATCH --ntasks=XXXmpinodesXXX
#SBATCH --cpus-per-task=XXXthreadsXXX
#SBATCH --nodes=XXXextra3XXX
#SBATCH --gres=gpu:XXXextra3XXX
#SBATCH --distribution=cyclic
#SBATCH --mem=XXXextra1XXX
#SBATCH --time=XXXextra2XXX
#SBATCH --output=XXXoutfileXXX
#SBATCH --error=XXXerrfileXXX
#SBATCH --open-mode=append
#SBATCH --no-requeue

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
