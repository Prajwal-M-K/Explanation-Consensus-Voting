"""consensus_bench: a planted-truth benchmark for explanation consensus on time-to-event data.

A zoo of six survival models (penalised additive, random survival forest, XGBoost-AFT, Mamba,
Transformer, Neural-ODE) is trained on three cohorts. Their per-sample group attributions are
combined into a consensus, and planted drivers and shortcuts show when the consensus admits a
shortcut or keeps out a true driver.

Subpackages and modules
    data         cohorts (ADNI, PhysioNet 2019 sepsis, DroughtED), shared arrays, feature groups
    models       the model zoo and its deep members
    survival     discrete-time likelihood, C-index and cluster bootstraps
    attribution  occlusion attribution and agreement statistics
    synth        planted-truth outcome and shortcut generator
    voting       consensus rules (mean rank, median rank, top-k votes, ...)
    analysis     accuracy filter, agreement gate, usage test, admission analyses
    experiments  resumable training runs; store holds them on disk
    pipeline     the staged pipeline behind scripts/run_cohort.py
    design       study constants shared by the pipeline and the analysis scripts
"""

__version__ = '1.0.0'
