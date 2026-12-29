#!/bin/bash
# A-6, only after LOCK_A6.md5 exists and the GPU is free: the run, then the analysis once.
cd /data/huong5_maisi; [ -f LOCK_A6.md5 ] || { echo "A-6 IS NOT LOCKED"; exit 1; }; pgrep -f "cham_k.py" >/dev/null && { echo "paper 29 still uses the GPU"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 MALLOC_ARENA_MAX=2; P="env -u PYTHONPATH nice -n 15 venv/bin/python -W ignore"
$P src/a6_run.py that > logs/a6_run.out 2>&1; grep -q "A6 RUN DONE" logs/a6_run.out || { echo "A6 RUN STOPPED"; tail -4 logs/a6_run.out; exit 1; }
$P src/a6_analyze.py that > logs/a6_analyze.out 2>&1 && md5sum results/loss_A6.json > LOCK_KQ_A6.md5 && echo "A6 DONE" || { echo "A6 ANALYSIS FAILED"; tail -4 logs/a6_analyze.out; }
