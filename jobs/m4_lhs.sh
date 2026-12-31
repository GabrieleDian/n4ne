#!/bin/bash
# M4, the correlator side: the 17-point light-like limit of the 13-loop vector, 4 lanes, on GPUs (default) or CPU.
#   sbatch jobs/m4_lhs.sh                     (maxgpu, H100, n4ne_gpu)
#   sbatch -p maxcpu --constraint='9534|9554' jobs/m4_lhs.sh cpu
# Submit from a worktree frozen at a commit; the expectation is in scripts/m4_n17.py.
#SBATCH --partition=maxgpu
#SBATCH --nodes=1
#SBATCH --constraint=H100
#SBATCH --time=24:00:00
#SBATCH --job-name=n4ne-m4lhs
#SBATCH --output=logs/%x-%j.out
unset LD_PRELOAD
: "${N4NE_RUNS:?the directory for the outputs}"; RUNS=$(realpath -m "$N4NE_RUNS")       # and the Python environment active at submission
cd "$SLURM_SUBMIT_DIR"
BACKEND=${1:-gpu}
echo "commit $(git rev-parse HEAD) host $(hostname) cpus $SLURM_CPUS_ON_NODE backend $BACKEND"
sha256sum scripts/m4_n17.py
lscpu | grep 'Model name'
if [ "$BACKEND" = gpu ]; then
  nvidia-smi --query-gpu=name,memory.total,driver_version,clocks.max.sm --format=csv
  export N4NE_BIN_DIR=$RUNS/$SLURM_JOB_ID/bin
  make -C native OUT=$N4NE_BIN_DIR cpu gpu || exit 1
else
  export N4NE_BIN_DIR=$RUNS/$SLURM_JOB_ID/bin
  make -C native OUT=$N4NE_BIN_DIR cpu || exit 1
fi
OUT=$RUNS/$SLURM_JOB_ID
mkdir -p $OUT
/usr/bin/time -v python scripts/m4_n17.py lhs --backend $BACKEND --work $RUNS/work \
    --threads $SLURM_CPUS_ON_NODE --json $OUT/m4_lhs.json 2> $OUT/m4_lhs.time
rc=$?; echo "rc=$rc"
grep -E 'Elapsed|Maximum resident' $OUT/m4_lhs.time
exit $rc
