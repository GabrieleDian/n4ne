#!/bin/bash
# usage: runsplit.sh "<switches>" n mod jobs outprefix
sw="$1"; n=$2; mod=$3; jobs=$4; out=$5
seq 0 $((mod-1)) | xargs -P $jobs -I{} sh -c "./plantri_ham $sw $n {}/$mod ${out}_{}.pc 2> ${out}_{}.log"
awk '/HAMFILTER/{split($3,a,"=");split($4,b,"=");c+=a[2];h+=b[2]} END{print "TOTAL checked="c" nonham="h}' ${out}_*.log
