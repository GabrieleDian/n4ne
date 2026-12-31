#!/bin/bash
# In which dimensions do the light-like relations hold (scripts/ll_dimension.py, native/llmat evalx)?
# Submit from a worktree frozen at a commit:
#   sbatch --export=ALL,L=9 jobs/ll_dimension.sh
#SBATCH --partition=maxcpu
#SBATCH --nodes=1
#SBATCH --constraint=9534|75F3
#SBATCH --time=4:00:00
#SBATCH --job-name=n4ne-lldim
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
/usr/bin/time -v python scripts/ll_dimension.py $L --vectors results/lightlike_rank/L${L}_kernel_vectors.json.gz \
    --dims ${DIMS:-4,5,6,7,8,9,10,11,12} --threads $SLURM_CPUS_ON_NODE --work $OUT/work --json $OUT/ll_dimension_L$L.json \
    2> $OUT/ll_dimension_L$L.time
rc=$?; echo "rc=$rc"; grep -E 'Elapsed|Maximum resident' $OUT/ll_dimension_L$L.time
exit $rc
