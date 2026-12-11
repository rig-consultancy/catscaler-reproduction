#!/usr/bin/env bash
# Does smoother data close the gap to the paper? Resumable; logs in outputs/logs/.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
mkdir -p outputs/logs
run() {  # name, args...
  local name=$1; shift
  if [ -f "outputs/$name/metrics.json" ]; then echo "skip $name"; return; fi
  echo "=== $name  $(date +%H:%M:%S)"
  $PY -m catscaler.train --run-name "$name" "$@" > "outputs/logs/$name.log" 2>&1 \
    && grep TEST "outputs/logs/$name.log" || echo "FAILED $name (see outputs/logs/$name.log)"
}
for M in catscaler dlinear transformer cnn_gru pcnn_lstm; do   # 5-min bins, windows every hour
  run "${M}_r5_P144" --model $M --pred-len 144 --resample 5 --train-stride 12 --eval-stride 12; done
for M in catscaler dlinear transformer cnn_gru pcnn_lstm; do   # 10-min bins (T=P=24 h)
  run "${M}_r10_P144" --model $M --pred-len 144 --resample 10 --train-stride 6 --eval-stride 6; done
for M in catscaler dlinear transformer; do                     # 1-min, only large functions (>= 8 pods)
  run "${M}_big_P144" --model $M --pred-len 144 --min-instances 8 --n-functions 8 \
    --train-stride 60 --eval-stride 60; done
echo "=== done $(date +%H:%M:%S)"
