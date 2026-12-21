
# by Mustafa C. BULAN and Prof. Hakan TEMELTAS
Department of Mechatronics Engineering
Department of Control and Automation Engieneering
Istanbul Technical University


# Simulation test bench for walking fatigue estimation: work package (v27)

This package collects the work behind the manuscript "A Simulation Test Bench for Walking Fatigue Estimation: Baselines, Onset Definition, and Robustness to Signature Strength" (target journal: Physiological Measurement). All content is in English. The study is entirely simulation based. It uses synthetic data only, with no human participants, no real recordings and no closed loop.

## Structure

- `code/exo_sim/`: simulator, dataset generation, models, baselines, evaluation and analysis scripts, plus the small result folders (`results_*`) used for the tables and figures.
- `code/myo_sim_physics/`: the fatigue physics module (`CumulativeFatigue` and joint coupling helpers). The simulator imports it as `myo_sim.physics`.

## Pipeline order

1. Data generation: `make_dataset.py` (training set) and `make_matrix.py` (experiment matrix and effect family exclusion set). `run_v5_gen.sh` queues all three.
2. Training: `train.py` with five 5-fold configurations (`run_v5_train.sh`), extra seeds (`run_v5_seeds.sh`) and the 60 epoch check (`run_v5_ep60.sh`).
3. Selection and evaluation: `select_model.py`, `evaluate.py`, `eval_v5.py`, `level_alarm.py`, `aggregate_seeds.py`, `ci_bootstrap.py`.
4. Baselines and gates: `baselines_gate1.py`, `baselines_gate1b.py`, `baselines_gate1c.py`, `gate2_map.py`, `gate2_report.py`, `run_gate2_map.sh`.
5. Robustness and onset analyses: `robustness.py`, `onset_sens.py`, `v23_curves.py`, `v23_retrain.py`, `v24_dprime.py`, `v24_drift.py`, `sweep_recovery.py`.
6. Physics pilot: `semg_physics_pilot.py`, `semg_pilot_analysis.py`, `semg_pilot_robust.py`.
7. Validation: `validate_v5.py`, `validate_fatigue_dynamics.py`, `validate_biomech_sensors.py`, `selftest.py`.

## Rebuilding the manuscript

The build uses the ONLYOFFICE document builder Python bindings. The scripts contain absolute paths (`/home/sandbox/paper_v27/...`) that must be adapted to your machine. Table values are read from the result files in `code/exo_sim/results_*`.

## Environment

- Python 3 with numpy, scipy, h5py, matplotlib, scikit-learn and torch.
- mujoco for the simulator (`run_simulation.py`, `model_builder.py`, `kinematics.py`).
- The `myo_sim` package with the MyoFullBody musculoskeletal model. The model files are NOT included here. Only the physics module is included.
- The shell scripts hard-code `/home/sandbox/exo_sim`, `/home/sandbox/pylibs` and `/opt/venv/bin/python`. Adapt these paths before use.

## Key results (as reported in the manuscript)

- 96 sessions: 47 fatigue and 49 control sessions (5.68 h), from 16 subjects and 6 scenarios, with 13 IMUs and 22 sEMG channels. Onset is defined at fatigue index 0.2.
- A clock that knows only elapsed time detects 36 of 47 sessions after 58 s, with 8.6 false alarms per hour, AUROC 0.708, and alarms in all 49 control sessions. A constant predictor has AUROC 0.460.
- Boosting detects 45 of 47 sessions after 20 s with no false alarm. The compact state space model detects 45 of 47 after 19 s.
- With onset at 0.3, the learned models detect 9 of 46 sessions.
- The standardized shift d prime at signature scales 0.25, 0.5, 1.0 and 1.5 is 2.5, 4.3, 7.9 and 11.3.
- Physics pilot: gluteus maximus gain 3.38 against 1.12 to 1.72 for the other muscles.
- All fatigue effects are assumptions. The bench tests estimators and does not describe real fatigue.
