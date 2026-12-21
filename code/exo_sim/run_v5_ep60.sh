#!/bin/sh
# 60 epoch test (seed 0, same data and split). The selection rule does not change. Resume per fold.
cd /home/sandbox/exo_sim
export PYTHONPATH=/home/sandbox/pylibs:/usr/local/bin
PY=/opt/venv/bin/python
PAR=${PAR:-2}
: > logs/v5e_jobs.txt
for k in 0 1 2 3 4; do for M in GraphMamba MambaOnly; do echo "$M $k" >> logs/v5e_jobs.txt; done; done
cat > logs/v5e_job.sh <<'EOS'
#!/bin/sh
cd /home/sandbox/exo_sim
M=$1; K=$2; NAME=${M}_calib_ep60
[ -f results_v5_ep60/$NAME/hist$K.json ] && exit 0
mkdir -p results_v5_ep60/$NAME
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 /opt/venv/bin/python train.py --data data/v5_train/npz --model $M --norm calib --modality both --folds 5 --epochs 60 --threads 1 --seed 0 --only_fold $K --out results_v5_ep60/$NAME >> logs/v5e_train_${NAME}_f$K.log 2>&1
EOS
cat logs/v5e_jobs.txt | xargs -P $PAR -L 1 sh logs/v5e_job.sh
for M in GraphMamba MambaOnly; do
  NAME=${M}_calib_ep60
  $PY train.py --data data/v5_train/npz --model $M --norm calib --modality both --folds 5 --epochs 60 --threads 1 --seed 0 --out results_v5_ep60/$NAME >> logs/v5e_train_${NAME}_final.log 2>&1 && touch results_v5_ep60/$NAME/done
done
touch results_v5_ep60/done_train
