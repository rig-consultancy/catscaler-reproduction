#!/usr/bin/env bash
# Full reproduction, most important first. Per-run logs in outputs/logs/.
# Skips runs that already have metrics.json, so it can be re-run after a stop.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
COMMON="--train-stride 60 --eval-stride 60"
mkdir -p outputs/logs
run() {  # name, args...
  local name=$1; shift
  if [ -f "outputs/$name/metrics.json" ]; then echo "skip $name"; return; fi
  echo "=== $name  $(date +%H:%M:%S)"
  $PY -m catscaler.train --run-name "$name" $COMMON "$@" > "outputs/logs/$name.log" 2>&1 \
    && grep TEST "outputs/logs/$name.log" || echo "FAILED $name (see outputs/logs/$name.log)"
}
# Table IV, P=144 row (also Table V rows 1 and 4)
for M in catscaler dlinear transformer cnn_gru pcnn_lstm; do run "${M}_P144" --model $M --pred-len 144; done
# Forecaster used by the scaler: CPU+memory, larger functions (incl. paper's #72, #150)
run catscaler_cpumem_P144 --model catscaler --pred-len 144 --targets 0 1 --min-instances 8 --n-functions 8
# Table V ablations
run trans_mlp_P144 --model trans_mlp --pred-len 144
run trans_mlp_cam_P144 --model trans_mlp_cam --pred-len 144
# Table IV, P=96 and P=48 rows
for P in 96 48; do
  for M in catscaler dlinear transformer cnn_gru pcnn_lstm; do run "${M}_P${P}" --model $M --pred-len $P; done
done
# Scaler (Table VII) and replay (Table VIII proxy)
if [ -f outputs/catscaler_cpumem_P144/best.pt ]; then
  echo "=== scaler $(date +%H:%M:%S)"
  $PY -m catscaler.scaling.train_scaler --ckpt outputs/catscaler_cpumem_P144/best.pt > outputs/logs/scaler.log 2>&1; tail -6 outputs/logs/scaler.log
  echo "=== simulate $(date +%H:%M:%S)"
  $PY -m catscaler.scaling.simulate > outputs/logs/simulate.log 2>&1; tail -5 outputs/logs/simulate.log
fi
echo "=== done $(date +%H:%M:%S)"
