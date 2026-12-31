#!/bin/bash
# How many f-graph coefficients the maximal light-like limit fixes at loop L (scripts/ll_rank.py, native/llmat).
# Submit from a worktree frozen at a commit:
#   sbatch --export=ALL,L=9 jobs/ll_rank.sh
#   sbatch --export=ALL,L=8,ARGS=--rhs-native jobs/ll_rank.sh      # also solve the match with the on-shell RHS
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --constraint=75F3
#SBATCH --time=24:00:00
#SBATCH --job-name=n4ne-llrank
#SBATCH --output=logs/%x-%j.out
unset LD_PRELOAD
: "${N4NE_RUNS:?the directory for the outputs}"; RUNS=$(realpath -m "$N4NE_RUNS")       # and the Python environment active at submission
cd "$SLURM_SUBMIT_DIR"
: "${L:?set L}"
echo "commit $(git rev-parse HEAD) dirty $(git status --porcelain -- native scripts src | wc -l) host $(hostname) cpus $SLURM_CPUS_ON_NODE L $L"
lscpu | grep 'Model name'
export N4NE_BIN_DIR=$RUNS/$SLURM_JOB_ID/bin
make -C native OUT=$N4NE_BIN_DIR cpu || exit 1
OUT=$RUNS/$SLURM_JOB_ID
mkdir -p $OUT
/usr/bin/time -v python scripts/ll_rank.py $L --work $OUT/work --threads $SLURM_CPUS_ON_NODE --json $OUT/ll_rank_L$L.json \
    ${ARGS:-} 2> $OUT/ll_rank_L$L.time
rc=$?; echo "rc=$rc"; grep -E 'Elapsed|Maximum resident' $OUT/ll_rank_L$L.time
rm -f $OUT/work/L$L/*.bin            # the matrices (GBs); the JSON keeps the result
exit $rc
