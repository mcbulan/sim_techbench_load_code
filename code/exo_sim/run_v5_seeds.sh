#!/bin/sh
# Training with 3 extra seeds (101, 202, 303) for GraphMamba and MambaOnly. The selection rule does not change.
# Resume per fold: skipped if hist<k>.json exists. Output: results_v5_seeds/<Model>_calib_s<seed>
cd /home/sandbox/exo_sim
export PYTHONPATH=/home/sandbox/pylibs:/usr/local/bin
PY=/opt/venv/bin/python
EP=${EP:-30}; PAR=${PAR:-2}
MODELS="GraphMamba MambaOnly"; SEEDS="101 202 303"
mkdir -p results_v5_seeds
: > logs/v5s_jobs.txt
for S in $SEEDS; do for k in 0 1 2 3 4; do for M in $MODELS; do echo "$M $S $k" >> logs/v5s_jobs.txt; done; done; done
cat > logs/v5s_job.sh <<'EOS'
#!/bin/sh
cd /home/sandbox/exo_sim
M=$1; S=$2; K=$3
NAME=${M}_calib_s$S
[ -f results_v5_seeds/$NAME/hist$K.json ] && exit 0
mkdir -p results_v5_seeds/$NAME
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 /opt/venv/bin/python train.py --data data/v5_train/npz --model $M --norm calib --modality both --folds 5 --epochs $EP --threads 1 --seed $S --only_fold $K --out results_v5_seeds/$NAME >> logs/v5s_train_${NAME}_f$K.log 2>&1
EOS
export EP
cat logs/v5s_jobs.txt | xargs -P $PAR -L 1 sh logs/v5s_job.sh
for S in $SEEDS; do for M in $MODELS; do
  NAME=${M}_calib_s$S
  $PY train.py --data data/v5_train/npz --model $M --norm calib --modality both --folds 5 --epochs $EP --threads 1 --seed $S --out results_v5_seeds/$NAME >> logs/v5s_train_${NAME}_final.log 2>&1 && touch results_v5_seeds/$NAME/done
done; done
touch results_v5_seeds/done_train
