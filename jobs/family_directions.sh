#!/bin/bash
# The 17-point light-like limit of the two 13-loop free families' kernel directions (scripts/family_directions.py).
#   sbatch jobs/family_directions.sh          (submit from a worktree frozen at a commit)
# Reads GR-11's late.bin from the L = 13 run directory under its chain lock (mkdir chain.lock, the job id inside,
# released only if it is ours), copies it, and works on the copy.
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --time=04:00:00
#SBATCH --job-name=n4ne-famdir
#SBATCH --output=logs/%x-%j.out
unset LD_PRELOAD
: "${N4NE_RUNS:?the directory for the outputs}"; RUNS=$(realpath -m "$N4NE_RUNS")       # and the Python environment active at submission
export BOOTSTRAP_RULES_ENGINE=nauty      # production digests (family.npz) are nauty certificates
cd "$SLURM_SUBMIT_DIR"
echo "commit $(git rev-parse HEAD) host $(hostname) cpus $SLURM_CPUS_ON_NODE"
sha256sum scripts/family_directions.py
lscpu | grep 'Model name'
OUT=$RUNS/$SLURM_JOB_ID
mkdir -p $OUT/work
D=${N4_L13_RUN:?the 13-loop run of n4-sym-correlator-13-loops}
ME="slurm-$SLURM_JOB_ID"
if ! mkdir $D/chain.lock 2>/dev/null; then
    echo "## REFUSED: the chain lock $D/chain.lock is held by $(cat $D/chain.lock/job 2>/dev/null)"; exit 3
fi
echo "$ME" > $D/chain.lock/job
cp $D/late.bin $OUT/late.bin; CPRC=$?
if [ "$(cat $D/chain.lock/job 2>/dev/null)" = "$ME" ]; then rm -r $D/chain.lock && echo "chain lock released"; fi
[ $CPRC = 0 ] || { echo "copy failed"; exit 4; }
export N4NE_BIN_DIR=$OUT/bin
make -C native OUT=$N4NE_BIN_DIR cpu || exit 1
/usr/bin/time -v python scripts/family_directions.py extract --late $OUT/late.bin \
    --family ${N4_WORK:?}/gr8k/family.npz --work $OUT/work --procs $SLURM_CPUS_ON_NODE \
    2> $OUT/extract.time || { echo "extract failed"; tail -20 $OUT/extract.time; exit 5; }
/usr/bin/time -v python scripts/family_directions.py run --work $OUT/work --threads $SLURM_CPUS_ON_NODE \
    --json $OUT/family_directions.json 2> $OUT/run.time
rc=$?; echo "rc=$rc"
grep -E 'Elapsed|Maximum resident' $OUT/extract.time $OUT/run.time
exit $rc
