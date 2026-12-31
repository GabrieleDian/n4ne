#!/bin/bash
# M4, the amplitude side: the 17-point squared tree amplitude from stacked on-shell diagrams, 4 lanes.
#   sbatch jobs/m4_rhs.sh        (submit from a worktree frozen at a commit; the expectation is in scripts/m4_n17.py)
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --constraint=9534|9554
#SBATCH --time=12:00:00
#SBATCH --job-name=n4ne-m4rhs
#SBATCH --output=logs/%x-%j.out
unset LD_PRELOAD
: "${N4NE_RUNS:?the directory for the outputs}"; RUNS=$(realpath -m "$N4NE_RUNS")       # and the Python environment active at submission
cd "$SLURM_SUBMIT_DIR"
echo "commit $(git rev-parse HEAD) host $(hostname) cpus $SLURM_CPUS_ON_NODE"
sha256sum scripts/m4_n17.py
lscpu | grep 'Model name'
export N4NE_BIN_DIR=$RUNS/$SLURM_JOB_ID/bin
make -C native OUT=$N4NE_BIN_DIR cpu || exit 1
OUT=$RUNS/$SLURM_JOB_ID
mkdir -p $OUT
/usr/bin/time -v python scripts/m4_n17.py rhs --work $RUNS/work --threads $SLURM_CPUS_ON_NODE \
    --json $OUT/m4_rhs.json 2> $OUT/m4_rhs.time
rc=$?; echo "rc=$rc"
grep -E 'Elapsed|Maximum resident' $OUT/m4_rhs.time
exit $rc
