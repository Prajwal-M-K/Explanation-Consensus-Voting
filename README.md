# Explanation consensus as voting

Code for the paper *Explanation Consensus as Voting: Agreement Rewards What Models Can Read*
(Kashyap, Reddy, Aithal, Rishikesh and Das; submitted to *Machine Learning*). The paper treats a
consensus of feature explanations across models as a vote, and tests on a planted-truth benchmark
which features each voting rule admits.

Six survival models predict a time-to-event outcome at similar accuracy by different mechanisms:

- a penalised additive model (`additive`);
- a Random Survival Forest (`rsf`);
- XGBoost-AFT (`xgb`);
- Mamba (`mamba`);
- a causal Transformer (`transformer`);
- a Neural-ODE (`neural_ode`).

Each model's explanation is an occlusion attribution over feature groups. The consensus combines
the models' per-sample rankings, by default as a mean rank.

The code builds a planted-truth benchmark on each of three real cohorts. Synthetic outcomes are
drawn from known drivers. Shortcut carriers are then added at three strengths, in three families:

- universal: every model can read it;
- high-order: only interaction models can read it;
- temporal: only sequence models can read it.

The benchmark measures how often the consensus admits the shortcut to its top four groups. It
also explains that rate with a voting formula, c\* = (d − n)/(u − n), where:

- n is the rank the shortcut gets from models that do not use it;
- u is the rank it gets from models that do;
- d is the top-k cutoff;
- c\* is the share of models that must use the shortcut before it is admitted.

## Repository layout

```
consensus_bench/            the library
  design.py                 shared constants: zoo order, seeds, top k, folders
  data/                     SurvData arrays, the three cohort loaders, feature groups,
                            the data contract (validate.py) and fake raw files (fixtures.py)
  models/                   the six-model zoo (zoo.py), Mamba / Transformer (ttg.py), Neural-ODE (ode.py)
  survival.py               discrete-time likelihood, C-index, paired and cluster bootstraps
  attribution.py            occlusion group attribution, agreement, rank normalisation
  synth.py                  planted-truth generator, shortcut carriers, calibration
  experiments.py            resumable run units (fit, evaluate, attribute, save)
  store.py                  the run store (one .json / .npz / .pt per run)
  analysis.py               gates, shortcut-usage test, failure boundary, sub-zoos, driver recovery
  voting.py                 consensus rules (mean rank, median rank, top-k votes, mean score,
                            unanimity, lineage-balanced mean, Copeland) and admission
  pipeline.py               the staged pipeline behind scripts/run_cohort.py
scripts/                    command-line entry points (see "Scripts and paper outputs")
results/                    the aggregate result tables behind the paper (no per-sample data)
tests/                      fast tests on generated fake data
```

## Install

Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .                   # or: pip install -r requirements.txt
pip install pytest                 # for the tests
```

## Data

No dataset is included. Put the raw files under `data/`, which git ignores.

| Cohort | Outcome | Source | Expected files |
|---|---|---|---|
| Sepsis | onset of sepsis in the ICU | PhysioNet Computing in Cardiology Challenge 2019, https://physionet.org/content/challenge-2019/1.0.0/ | `data/physionet2019/training_setA/*.psv`, `training_setB/*.psv` |
| Drought | onset of D1 drought in a US county | DroughtED, https://www.kaggle.com/datasets/cdminix/us-drought-meteorological-data | `data/droughted/{train,validation,test}_timeseries.csv`, `soil_data.csv` |
| ADNI | conversion from MCI to dementia | Alzheimer's Disease Neuroimaging Initiative, https://adni.loni.usc.edu/ | `data/adni/{train,val,test}_final_biovalid.csv` |

ADNI data require an approved application and cannot be redistributed. The ADNI loader
(`consensus_bench/data/adni.py`) reads cleaned visit-level tables with a fixed participant-level
split. These tables are built by the preprocessing of our earlier ADNI study, released at
https://github.com/Prajwal-M-K/Time-then-Graph-vs-Graph-then-Time: run
`python scripts/prepare_data.py` there on the downloaded ADNI tables, then copy its output
`data/processed/{train,val,test}.csv` to `data/adni/{train,val,test}_final_biovalid.csv` here.
The loader's docstring and `consensus_bench/data/adni_node_mapping.json` list the columns it
needs.

Cite the data sources as follows:

- PhysioNet 2019: Reyna et al., *Critical Care Medicine* 2020 (CC BY 4.0).
- DroughtED: Minixhofer et al., ICML 2021 Climate Change AI workshop.
- ADNI: follow the ADNI data use agreement.

## Check the install without data

```bash
python scripts/run_cohort.py --cohort sepsis --smoke --fixtures
python scripts/run_cohort.py --cohort drought --smoke --fixtures
pytest -q
```

`--fixtures` writes small fake raw files in the PhysioNet and DroughtED formats. `--smoke` then
runs every stage on them with tiny training budgets, in a temporary folder. Each run takes a few
minutes on a CPU and ends with `SMOKE RUN PASSED`.

## Run order

Run every command from the repository root.

- Outputs go to `runs/<cohort>/`; change this with `--runs-root`.
- Prepared arrays go to `cache/`; change this with `--cache`.
- The result tables go to `results/`; change this with `--results`.

### 1. The pipeline, per cohort

Each stage is resumable: a finished run is skipped.

```bash
python scripts/run_cohort.py --cohort sepsis --raw data/physionet2019 --stages data
python scripts/run_cohort.py --cohort sepsis --stages real gates calibrate benchmark analyze
```

Repeat for `--cohort drought` (with `--raw data/droughted`) and `--cohort adni` (with
`--raw data/adni`).

| Stage | What it does |
|---|---|
| `data` | Builds the prepared arrays from the raw files, checks the data contract and writes the feature groups |
| `real` | Fits the six models on the real outcome, 5 seeds each, and stores test predictions and attributions |
| `gates` | Runs the accuracy and agreement gates on the real data and fixes the benchmark zoo |
| `calibrate` | Checks the planted drivers and calibrates the synthetic signal to the real XGBoost C-index |
| `benchmark` | Fits the zoo on the clean and the nine shortcut configurations |
| `analyze` | Runs the shortcut-usage test, the failure boundary, the sub-zoo admission, driver recovery and the within-model checks; writes `runs/<cohort>/analysis/` |

### 2. Experiments that train extra models

```bash
python scripts/gap_driver.py --cohort sepsis --stages check train analyze
python scripts/driver_readability.py --cohort sepsis --stages fit usage consensus
```

`gap_driver.py` plants a true driver in the temporal shortcut's carrier and retrains the zoo on
it. `driver_readability.py` tests which models read each true driver by redrawing it in the test
split. It refits the static models and reloads the stored deep models. Run both scripts for each
cohort.

### 3. Analyses of the stored runs (CPU, no training)

```bash
python scripts/aggregator_check.py
python scripts/rank_decomposition.py
python scripts/topk_sensitivity.py
python scripts/voting_sim.py
python scripts/split_audit.py
python scripts/trust_signal_checks.py
python scripts/consensus_checks.py        # after aggregator_check, rank_decomposition and gap_driver
python scripts/admission_ci.py            # after aggregator_check, consensus_checks and gap_driver
python scripts/make_figures.py            # reads results/ and runs/<cohort>/analysis/
```

`make_figures.py` reads the per-cohort tables from `results/cohorts/` by default. These are copies
of `runs/<cohort>/analysis/subzoo.csv` and `analysis/gapdriver/{subzoo,formula}.csv`. To use a
fresh run instead, pass `--runs-root runs`.

## Scripts and paper outputs

| Paper output | Produced by | Files |
|---|---|---|
| Table 3 (real-data accuracy and agreement) | `run_cohort.py` stages `real`, `gates` | `runs/<cohort>/analysis/gates.md` |
| Table 4 (mean-rank admission by family and strength) | `run_cohort.py` stage `analyze` | `analysis/c2_plain.csv`, `usage_test.csv` |
| Figure 1 (admission against coverage) | `make_figures.py` | `analysis/subzoo.csv` |
| Figures 2 and 3, Table 5 (voting formula and its fit) | `rank_decomposition.py` | `results/rank_decomposition/` |
| Table 6 (five rules and Copeland) | `aggregator_check.py`, `consensus_checks.py --checks 5` | `results/aggregator_check/full_zoo.csv`, `results/consensus_checks/copeland_*.csv` |
| Figure 4 (rules against coverage) | `aggregator_check.py`, `make_figures.py` | `results/aggregator_check/subzoo_temporal.csv` |
| Table 7 (temporal driver by readers' coverage) | `driver_readability.py` | `analysis/driver_subzoo.csv` |
| Table 8, Figure 5 (gap driver against the temporal shortcut) | `gap_driver.py`, `make_figures.py` | `analysis/gapdriver/` |
| Table 9 (readability against truth) | `driver_readability.py`, `aggregator_check.py`, `gap_driver.py` | `analysis/driver_consensus.csv`, `analysis/gapdriver/full_zoo.csv` |
| Table B2 (shortcut users) | `run_cohort.py` stage `analyze` | `analysis/usage_test.csv` |
| Table B3 (synthetic test C-index) | `consensus_checks.py --checks 6` | `results/consensus_checks/synthetic_cindex.csv` |
| Table C1 (temporal sub-zoo admission) | `aggregator_check.py` | `results/aggregator_check/subzoo_temporal.csv` |
| Tables C2, C3 (simulated voters) | `voting_sim.py`, `consensus_checks.py --checks 4` | `results/voting_sim/`, `results/consensus_checks/voters.csv` |
| Table C4 (driver readers) | `driver_readability.py` | `analysis/driver_usage.csv`, `driver_consensus.csv` |
| Tables C5, C6 (gap-driver usage and sub-zoos) | `gap_driver.py`, `consensus_checks.py --checks 2` | `analysis/gapdriver/usage.csv`, `results/consensus_checks/matched_*.csv` |
| Table C7 (agreement against correctness) | `run_cohort.py` stage `analyze`, `trust_signal_checks.py` | `analysis/c3_by_model.csv`, `results/trust_signal_checks/output.txt` |
| Tables C8, C9 (driver recovery) | `run_cohort.py` stage `analyze`, `split_audit.py` | `analysis/driver_recovery.csv`, `results/split_audit/driver_recovery_ci.csv` |
| Table C10 (displaced groups) | `consensus_checks.py --checks 1` | `results/consensus_checks/displacement_*.csv` |
| Formula baseline, tie-breaking, top-k sensitivity (text) | `consensus_checks.py --checks 3 7`, `topk_sensitivity.py` | `results/consensus_checks/formula_baseline.csv`, `tie_breaking.csv`, `results/topk_sensitivity/` |
| Validation-split checks (text) | `split_audit.py` | `results/split_audit/` |
| Table C11, Appendix C.10 (95% cluster-bootstrap intervals for Tables 4, 6 and 8) | `admission_ci.py` | `results/admission_ci/` |

The folder `results/` holds the tables from the paper's runs. Each script that writes there
reproduces its table from the stored runs.

## Hardware

The deep models (Mamba, Transformer, Neural-ODE) use a GPU when PyTorch finds one, and the CPU
otherwise.

- On a GPU, a full cohort takes several hours. The pipeline fits 6 models × 5 seeds on the real
  data and on 10 benchmark configurations.
- On a CPU, the full pipeline is too slow to be practical.
- The smoke runs, the tests and the analyses of stored runs (step 3) need only a CPU.

Training is seeded. On the same hardware and library versions, a rerun reproduces the stored
predictions. The Random Survival Forest is fitted with several threads, so its floating-point sums
can differ in the last bit between runs.

## Design notes

- **Zoo order.** `design.ZOO_ORDER` fixes the order of the models wherever a consensus is formed.
  Ties in the consensus ranking are broken by group order, so keep this order to reproduce the
  tables. `consensus_checks.py --checks 7` measures the effect of sharing tied places instead.
- **What the models see.** The static models (additive, RSF, XGBoost) see only the last time step.
  The sequence models see the whole history and the gaps between steps. The additive model cannot
  represent interactions.
- **How the sequence models read the units.** Each unit gets a learned identity vector. Each
  unit's encoding is projected to 8 numbers, and the units are concatenated.
- **Shortcuts are not causes.** Carriers are generated from the synthetic outcome and are never
  fed into it. They are decorrelated in the shifted test split. All three carriers exist in every
  configuration, as noise when inactive.
- **One calibration per benchmark.** The calibration fixes the synthetic outcomes. `calibrate`
  keeps an existing calibration, and `analyze` refuses to mix runs scored on different outcomes.
- **Static models are not saved.** A fitted RSF is hundreds of MB, so only the static models'
  predictions and attributions are stored. Those are all the analyses need.

## License

The code is released under the MIT License (see `LICENSE`). The license covers the code and the
aggregate result tables only, not the datasets, which keep their own terms.
