#!/bin/sh
# Parallel training per fold (each fold a separate process), hist<k>.json is written when a fold completes, resumes where it left off
cd /home/sandbox/exo_sim
export PYTHONPATH=/home/sandbox/pylibs:/usr/local/bin
PY=/opt/venv/bin/python
DATA=data/v5_train/npz; RES=results_v5; EP=${EP:-30}; PAR=${PAR:-8}
CONFIGS="GraphMamba:calib:both MambaOnly:calib:both TCN_Attn:calib:both LSTM:calib:both Transformer:calib:both"
: > logs/v5_jobs.txt
for k in 0 1 2 3 4; do for C in $CONFIGS; do echo "$C $k" >> logs/v5_jobs.txt; done; done
cat > logs/v5_job.sh <<'EOS'
#!/bin/sh
cd /home/sandbox/exo_sim
IFS=: read M N MO REST <<EOF2
$1
EOF2
K=$2
NAME=${M}_${N}; [ "$MO" != "both" ] && NAME=${NAME}_${MO}
[ -f results_v5/$NAME/hist$K.json ] && exit 0
mkdir -p results_v5/$NAME
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 /opt/venv/bin/python train.py --data data/v5_train/npz --model $M --norm $N --modality $MO --folds 5 --epochs $EP --threads 1 --only_fold $K --out results_v5/$NAME >> logs/v5_train_${NAME}_f$K.log 2>&1
EOS
export EP
cat logs/v5_jobs.txt | xargs -P $PAR -L 1 sh logs/v5_job.sh
# final pass: all folds are skipped, log.json is rewritten
for C in $CONFIGS; do
  IFS=: read M N MO REST <<EOF3
$C
EOF3
  NAME=${M}_${N}; [ "$MO" != "both" ] && NAME=${NAME}_${MO}
  $PY train.py --data $DATA --model $M --norm $N --modality $MO --folds 5 --epochs $EP --threads 1 --out results_v5/$NAME >> logs/v5_train_${NAME}_final.log 2>&1 && touch results_v5/$NAME/done
done
$PY evaluate.py --results $(ls -d results_v5/*/) --out results_v5/summary >> logs/v5_eval_summary.log 2>&1
touch results_v5/summary/done_all
