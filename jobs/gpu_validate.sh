#!/bin/bash
# The GPU correlator kernel: equality with the CPU kernel (n = 11-13, an n = 17 sample) and M3 reproduced at n = 16.
#   sbatch jobs/gpu_validate.sh            (submit from a worktree frozen at a commit)
#   sbatch --constraint=A100 jobs/gpu_validate.sh   (another card)
#SBATCH --partition=maxgpu
#SBATCH --nodes=1
#SBATCH --constraint=H100
#SBATCH --time=04:00:00
#SBATCH --job-name=n4ne-gpuval
#SBATCH --output=logs/%x-%j.out
unset LD_PRELOAD
RUNS=${N4NE_RUNS:?the directory for the outputs}       # and the Python environment active at submission
cd "$SLURM_SUBMIT_DIR"
echo "commit $(git rev-parse HEAD) host $(hostname) cpus $SLURM_CPUS_ON_NODE"
lscpu | grep 'Model name'
nvidia-smi --query-gpu=name,memory.total,driver_version,clocks.max.sm --format=csv
export N4NE_BIN_DIR=$RUNS/$SLURM_JOB_ID/bin
make -C native OUT=$N4NE_BIN_DIR cpu gpu || exit 1
OUT=$RUNS/$SLURM_JOB_ID
mkdir -p $OUT
/usr/bin/time -v python scripts/gpu_validate.py --threads $SLURM_CPUS_ON_NODE --work $OUT/work \
    --m3 $RUNS/25386679/m3_n16.json --m3-work $RUNS/work \
    --json $OUT/gpu_validate.json 2> $OUT/gpu_validate.time
echo "rc=$?"
grep -E 'Elapsed|Maximum resident' $OUT/gpu_validate.time
