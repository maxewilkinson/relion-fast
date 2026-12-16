#!/bin/bash
#SBATCH --job-name=XXXnameXXX
#SBATCH --partition=XXXqueueXXX
#SBATCH --nodes=1
#SBATCH --ntasks=XXXmpinodesXXX
#SBATCH --cpus-per-task=XXXthreadsXXX
#SBATCH --gres=gpu:XXXgpusXXX
#SBATCH --mem=XXXextra1XXX
#SBATCH --time=XXXextra2XXX
#SBATCH --array=XXXarrayXXX
#SBATCH --output=XXXoutfileXXX
#SBATCH --error=XXXerrfileXXX
#SBATCH --open-mode=append
#SBATCH --no-requeue
#
# RELION job submission template for SLURM: one template for all job types (see relion_env.sh).
# RELION fills in the partition ("auto" in the GUI: gpu or cpu from the job's options, gpushort,gpu or cpushort,cpu
# for wall times up to 2 h), the number of GPUs (none for jobs that do not use GPUs with the options chosen: the
# --gres line is then left out, because any --gres=gpu request, even of 0 GPUs, moves a job to the gpu partition on
# this cluster), the SLURM array (motion correction, CTF estimation, picking, extraction, polishing; the line is left out for jobs that are not arrays), memory and wall time.
#
# All MPI processes run on one node: MPI across nodes is not reliable on this cluster, and a node has up to
# 8 GPUs and 128 cores. Several nodes are used through SLURM arrays instead.

echo "=== RELION XXXnameXXX: SLURM job ${SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+ (array task ${SLURM_ARRAY_TASK_ID} of ${SLURM_ARRAY_TASK_COUNT})} on $(hostname -s), partition ${SLURM_JOB_PARTITION}, $(date)"
echo "    XXXmpinodesXXX MPI process(es) x XXXthreadsXXX thread(s), XXXgpusXXX GPU(s), memory XXXextra1XXX, wall time XXXextra2XXX"
if [ "XXXgpusXXX" -gt 0 ] && command -v nvidia-smi > /dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/    GPU /'
fi

module load gcc cuda openmpi > /dev/null 2>&1

# OpenMPI: use the InfiniBand (IPoIB) subnet for TCP traffic (the ethernet bond has intermittent connection failures)
export OMPI_MCA_btl_tcp_if_include=10.247.160.0/19

if [ "XXXmpinodesXXX" -gt 1 ]; then
    # Do not pin threads (OMP_PROC_BIND=TRUE pins thread 0 of every rank to the first CPU of its mask, which
    # collides with RELION's busy-polling MPI leader)
    export OMP_PROC_BIND=FALSE
    export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
fi

# At the wall-time limit (or scancel), SLURM sends SIGTERM only to this script, and kills everything 30 s later.
# The commands therefore run in their own process group, which gets the SIGTERM passed on.
START=$SECONDS
set -m
(
if [ "XXXmpinodesXXX" -gt 1 ]; then
    mpirun -n XXXmpinodesXXX --bind-to none --mca mpi_yield_when_idle 1 XXXcommandXXX
else
    XXXcommandXXX
fi
) &
PID=$!
set +m
trap 'kill -TERM -- -$PID 2> /dev/null; for i in $(seq 1 20); do kill -0 -- -$PID 2> /dev/null || break; sleep 1; done' TERM
wait $PID
RC=$?
# Killed (wall time, memory limit, scancel) or crashed without RELION noticing: mark the job as failed, so that the GUI
# does not show it as running forever
JOBDIR=$(dirname XXXoutfileXXX)
if [ $RC -ne 0 ] && [ ! -e $JOBDIR/RELION_JOB_EXIT_SUCCESS ] && [ ! -e $JOBDIR/RELION_JOB_EXIT_FAILURE ] && [ ! -e $JOBDIR/RELION_JOB_EXIT_ABORTED ]; then
    touch $JOBDIR/RELION_JOB_EXIT_FAILURE
    echo "=== RELION XXXnameXXX: the job stopped with exit code ${RC} (see run.err; for SLURM's reason: sacct -j ${SLURM_JOB_ID})" >&2
fi
echo "=== RELION XXXnameXXX${SLURM_ARRAY_TASK_ID:+ (array task ${SLURM_ARRAY_TASK_ID})}: exit code ${RC} after $(( (SECONDS - START) / 60 )) min $(( (SECONDS - START) % 60 )) s, $(date)"
exit $RC
