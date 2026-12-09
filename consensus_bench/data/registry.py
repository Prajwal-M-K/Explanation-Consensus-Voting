"""Registry of the three cohorts.

Each cohort module (adni.py, sepsis.py, drought.py) exposes the same small interface, so the
pipeline never branches on the cohort:

    CONFIGS         feature configurations (ADNI: cog_out / cog_in; the others: default)
    SYNTH_SPEC      where the planted drivers and shortcut carriers live (synth.SynthSpec)
    MODEL_SETTINGS  per-model training settings for the cohort ({} = the zoo defaults)
    SPLIT_KIND      'patient' (no cluster in two splits) or 'temporal' (same clusters, later
                    periods: DroughtED counties)
    load(config, raw_dir, cache_dir, rebuild, verbose, **kw) -> {'train', 'val', 'test'} SurvData
    build_groups(train) -> feature-group dict (data/groups.py format)
"""

import importlib
from typing import Dict, Optional

COHORTS = ('adni', 'sepsis', 'drought')


def module(name: str):
    if name not in COHORTS:
        raise ValueError(f"Unknown cohort {name!r}; choose from {COHORTS}")
    return importlib.import_module(f'{__package__}.{name}')


def load_cohort(name: str, config: Optional[str] = None, raw_dir: Optional[str] = None,
                cache_dir: str = 'cache', rebuild: bool = False, verbose: bool = True, **kw) -> Dict:
    """kw: cohort-specific options of the cohort's load() (sepsis: max_patients; drought: n_counties,
    every)."""
    m = module(name)
    return m.load(config or m.CONFIGS[0], raw_dir=raw_dir, cache_dir=cache_dir, rebuild=rebuild,
                  verbose=verbose, **kw)


def build_groups(name: str, train) -> Dict[str, Dict]:
    return module(name).build_groups(train)


def synth_spec(name: str):
    return module(name).SYNTH_SPEC


def configs(name: str):
    return tuple(module(name).CONFIGS)


def split_kind(name: str) -> str:
    return module(name).SPLIT_KIND


def model_settings(name: str) -> dict:
    """Per-model training settings for this cohort ({model: kwargs}); {} = the zoo defaults."""
    return {m: dict(kw) for m, kw in module(name).MODEL_SETTINGS.items()}
