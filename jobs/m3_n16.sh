#!/bin/bash
# M3: the 16-point light-like limit of the published and corrected 12-loop correlator vs stacked on-shell diagrams.
#   sbatch jobs/m3_n16.sh        (submit from a worktree frozen at a commit; the expectation is in scripts/m3_n16.py)
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --constraint=9534|9554|7H12
#SBATCH --time=16:00:00
#SBATCH --job-name=n4ne-m3
#SBATCH --output=logs/%x-%j.out
unset LD_PRELOAD
: "${N4NE_RUNS:?the directory for the outputs}"; RUNS=$(realpath -m "$N4NE_RUNS")       # and the Python environment active at submission
cd "$SLURM_SUBMIT_DIR"
echo "commit $(git rev-parse HEAD) host $(hostname) cpus $SLURM_CPUS_ON_NODE"
sha256sum scripts/m3_n16.py
lscpu | grep 'Model name'
export N4NE_BIN_DIR=$RUNS/$SLURM_JOB_ID/bin
make -C native OUT=$N4NE_BIN_DIR cpu || exit 1
OUT=$RUNS/$SLURM_JOB_ID
mkdir -p $OUT
/usr/bin/time -v python scripts/m3_n16.py --work $RUNS/work --threads $SLURM_CPUS_ON_NODE \
    --workers 32 --json $OUT/m3_n16.json 2> $OUT/m3.time
rc=$?; echo "rc=$rc"
grep -E 'Elapsed|Maximum resident' $OUT/m3.time
exit $rc
