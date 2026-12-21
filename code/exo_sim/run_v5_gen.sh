#!/bin/sh
# v5 data generation queue: training set, experiment matrix, effect family exclusion set (resumes where it left off)
cd /home/sandbox/exo_sim
export PYTHONPATH=/home/sandbox/pylibs:/usr/local/bin
PY=/opt/venv/bin/python
nice -n 10 $PY make_dataset.py --out data/v5_train --n_subjects 16 --start_subject 0 --workers 2 --nproc 8 >> logs/v5_train_gen.log 2>&1
nice -n 10 $PY make_matrix.py --set matrix --workers 2 --nproc 8 >> logs/v5_matrix_gen.log 2>&1
nice -n 10 $PY make_matrix.py --set excl --n_subjects 4 --workers 2 --nproc 8 >> logs/v5_excl_gen.log 2>&1
echo done > logs/v5_gen_done.txt
