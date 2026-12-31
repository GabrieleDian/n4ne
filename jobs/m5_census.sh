#!/bin/bash
# M5, the Hamiltonian-sector census of the 13-loop vector: validate the per-entry census mode of n4ne_gpu, run it
# on all 98 shards, analyze. Submit from a worktree frozen at a commit; the expectations are in scripts/m5_census.py.
#   sbatch jobs/m5_census.sh
#SBATCH --partition=maxgpu
#SBATCH --nodes=1
#SBATCH --constraint=H100
#SBATCH --time=24:00:00
#SBATCH --job-name=n4ne-m5
#SBATCH --output=logs/%x-%j.out
unset LD_PRELOAD
: "${N4NE_RUNS:?the directory for the outputs}"; RUNS=$(realpath -m "$N4NE_RUNS")       # and the Python environment active at submission
cd "$SLURM_SUBMIT_DIR"
echo "commit $(git rev-parse HEAD) host $(hostname) cpus $SLURM_CPUS_ON_NODE"
sha256sum scripts/m5_census.py
lscpu | grep 'Model name'
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export N4NE_BIN_DIR=$RUNS/$SLURM_JOB_ID/bin
make -C native OUT=$N4NE_BIN_DIR cpu gpu || exit 1
OUT=$RUNS/$SLURM_JOB_ID
W=$RUNS/work
mkdir -p $OUT
python scripts/m5_census.py validate --work $OUT/validate --threads $SLURM_CPUS_ON_NODE --json $OUT/m5_validate.json
rc=$?; echo "validate rc=$rc"; [ $rc = 0 ] || exit 1
/usr/bin/time -v python scripts/m5_census.py run --work $W --census-dir $OUT/census --threads $SLURM_CPUS_ON_NODE \
    --json $OUT/m5_run.json 2> $OUT/m5_run.time
rc=$?; echo "run rc=$rc"; grep -E 'Elapsed|Maximum resident' $OUT/m5_run.time; [ $rc = 0 ] || exit 1
python scripts/m5_census.py analyze --work $W --census-dir $OUT/census --json $OUT/m5_census.json
rc=$?; echo "analyze rc=$rc"; exit $rc
