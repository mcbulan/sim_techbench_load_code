#!/bin/bash
# Gate 2 map: number of work chunks fits the 2 core limit
cd /home/sandbox/exo_sim
export PYTHONPATH=/home/sandbox/pylibs OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
/opt/venv/bin/python gate2_map.py "$@"
