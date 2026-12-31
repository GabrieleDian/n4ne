#!/bin/bash
# The unrestricted eight-point (and 6, 7) extraction, trees and one loop, with the controls: run_n8.sh <prime> <procs> <output dir>. Primes = 3 mod 4, below 2^31.
S=$(cd "$(dirname "$0")" && pwd); mkdir -p "$3"; cd "$3" || exit 1; export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python $S/cells.py 8 300 $1
for n in 6 7 8; do
  OMP_NUM_THREADS=$2 python $S/products.py $n $1 $2 && python $S/fit_amplitudes.py $n $1 && OMP_NUM_THREADS=$2 python $S/corr.py $n $1 $2 && python $S/solve.py $n $1 && python $S/global_solve.py $n $1 || exit 1
  python $S/oneloop.py $n $1 $2 || exit 1
done
python $S/cuts.py $1 4 || exit 1
python $S/oneloop.py 8 $1 $2 nosqrt
for g in 0 1 2 3 4 5 6; do python $S/oneloop.py 8 $1 $2 control=$g; done
python $S/control.py 8 $1 side; python $S/control.py 8 $1 mid
