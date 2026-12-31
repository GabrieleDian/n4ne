#!/bin/bash
# Do the light-like relations hold before the limit in four dimensions (scripts/ll_independent_4d.py: k-gon partial
# limits on the light-like kernel, native/llmat evalp; the brute force over n! labellings, native/llmat evalsym)?
# Submit from a worktree frozen at a commit:
#   sbatch --export=ALL,L=9,RANKWORK=$N4NE_RUNS/<job of ll_rank.sh>/work/L9 jobs/ll_independent_4d.sh
# (comma-separated values such as KS=9,8 or PARTS=B,D go through the environment: KS=9,8 sbatch --export=ALL,...)
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --constraint=9534|75F3
#SBATCH --time=10:00:00
#SBATCH --job-name=n4ne-llind
#SBATCH --output=logs/%x-%j.out
unset LD_PRELOAD
: "${N4NE_RUNS:?the directory for the outputs}"; RUNS=$(realpath -m "$N4NE_RUNS")       # and the Python environment active at submission
cd "$SLURM_SUBMIT_DIR"
: "${L:?set L}" "${RANKWORK:?set RANKWORK}"
echo "commit $(git rev-parse HEAD) dirty $(git status --porcelain -- native scripts src | wc -l) host $(hostname) cpus $SLURM_CPUS_ON_NODE L $L"
lscpu | grep 'Model name'
export N4NE_BIN_DIR=$RUNS/$SLURM_JOB_ID/bin
make -C native OUT=$N4NE_BIN_DIR cpu || exit 1
OUT=$RUNS/$SLURM_JOB_ID
mkdir -p $OUT
/usr/bin/time -v python scripts/ll_independent_4d.py $L --vectors results/lightlike_rank/L${L}_kernel_vectors.json.gz \
    --rank-work $RANKWORK --ks ${KS:-$((L + 3)),$((L + 2)),$((L + 1))} --dims ${DIMS:-4,5} --full ${FULL:-1} \
    --parts ${PARTS:-A,B,C} --primes ${PRIMES:-2147483647,2147483629} ${ARGS:-} \
    --threads $SLURM_CPUS_ON_NODE --work $OUT/work \
    --json $OUT/ll_independent_4d_L$L.json 2> $OUT/ll_independent_4d_L$L.time
rc=$?; echo "rc=$rc"; grep -E 'Elapsed|Maximum resident' $OUT/ll_independent_4d_L$L.time
exit $rc
