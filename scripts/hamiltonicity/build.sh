#!/bin/bash
# Build plantri_ham: plantri 5.5 with the Hamiltonicity filter plugin hamfilter.c.
#
#     scripts/hamiltonicity/build.sh [build dir, default work/hamiltonicity]
#
# Then, in the build dir:
#     ./plantri_ham -pm4 -u 15                        # one process
#     ./runsplit.sh -pm4 18 2000 32 out/pm4_18        # res/mod split, 32 processes
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
B=${1:-$HERE/../../work/hamiltonicity}
URL=https://users.cecs.anu.edu.au/~bdm/plantri/plantri55.tar.gz
SHA=911cdf5bcca7294eb80f8f79fefc148183f7ba81da15b3aa4d6d2401a3bc7ded
mkdir -p "$B/out"
cd "$B"
[ -f plantri55.tar.gz ] || curl -sSfLO "$URL"
echo "$SHA  plantri55.tar.gz" | sha256sum -c -
tar xzf plantri55.tar.gz
cp plantri55/plantri.c "$HERE/hamfilter.c" "$HERE/runsplit.sh" .
cc -O3 -march=native -o plantri_ham '-DPLUGIN="hamfilter.c"' plantri.c
echo "built $B/plantri_ham"
