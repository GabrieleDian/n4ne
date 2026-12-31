#!/bin/bash
# One or more rungs of the ladder with the compiled kernel, on one maxcpu node.
#   sbatch jobs/ladder_native.sh "14 15"      (submit from a worktree frozen at a commit)
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --time=12:00:00
#SBATCH --job-name=n4ne-ladder
#SBATCH --output=logs/%x-%j.out
unset LD_PRELOAD
: "${N4NE_RUNS:?the directory for the outputs}"; RUNS=$(realpath -m "$N4NE_RUNS")       # and the Python environment active at submission
cd "$SLURM_SUBMIT_DIR"
echo "commit $(git rev-parse HEAD) host $(hostname) cpus $SLURM_CPUS_ON_NODE"
lscpu | grep 'Model name'
export N4NE_BIN_DIR=$RUNS/$SLURM_JOB_ID/bin
make -C native OUT=$N4NE_BIN_DIR cpu || exit 1
OUT=$RUNS/$SLURM_JOB_ID
mkdir -p $OUT
fail=0
for n in $1; do
  /usr/bin/time -v python scripts/native_ladder.py $n --threads $SLURM_CPUS_ON_NODE \
      --points 2305843009213693951:1,2147483647:2 --json $OUT/n$n.json 2> $OUT/n$n.time || fail=1
  tail -n 25 $OUT/n$n.time | grep -E 'Elapsed|Maximum resident'
done
exit $fail
