"""One file set per training run, so long sweeps survive interruptions.

Layout:  <root>/<stage>/<config>/<model>_s<seed>.json   metadata + scalar results
                                                    .npz    arrays (hazards, attributions, labels)
                                                    .pt     deep-model weights (optional)
The .json is written LAST, so its presence means the run completed; a run that
died half-way is simply redone.
"""

import glob
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


class RunStore:
    def __init__(self, root: str):
        self.root = root

    def _base(self, stage: str, config: str, model: str, seed: int) -> str:
        return os.path.join(self.root, stage, config, f'{model}_s{seed}')

    def exists(self, stage, config, model, seed) -> bool:
        return os.path.exists(self._base(stage, config, model, seed) + '.json')

    def save(self, stage, config, model, seed, record: Dict, arrays: Dict[str, np.ndarray],
             zoo_model=None) -> None:
        base = self._base(stage, config, model, seed)
        os.makedirs(os.path.dirname(base), exist_ok=True)
        np.savez_compressed(base + '.npz', **arrays)
        if zoo_model is not None and hasattr(zoo_model, 'save'):
            zoo_model.save(base + '.pt')
            record = {**record, 'weights': base + '.pt'}
        tmp = base + '.json.tmp'
        with open(tmp, 'w') as f:
            json.dump(_jsonable(record), f, indent=1)
        os.replace(tmp, base + '.json')

    def load(self, stage, config, model, seed) -> Tuple[Dict, Dict[str, np.ndarray]]:
        base = self._base(stage, config, model, seed)
        with open(base + '.json') as f:
            rec = json.load(f)
        z = np.load(base + '.npz', allow_pickle=False)
        return rec, {k: z[k] for k in z.files}

    def load_model(self, stage, config, model, seed, device: Optional[str] = None):
        from .models.zoo import DeepZooModel
        path = self._base(stage, config, model, seed) + '.pt'
        if not os.path.exists(path):
            raise FileNotFoundError(f"No saved weights for {stage}/{config}/{model}_s{seed} "
                                    f"(static members are not persisted).")
        return DeepZooModel.load(path, device=device)

    def table(self, stage: Optional[str] = None) -> pd.DataFrame:
        pattern = os.path.join(self.root, stage or '*', '*', '*.json')
        rows = []
        for p in sorted(glob.glob(pattern)):
            with open(p) as f:
                r = json.load(f)
            rows.append({k: v for k, v in r.items() if not isinstance(v, (list, dict))})
        return pd.DataFrame(rows)

    def completed(self, stage, config, models: List[str], seeds: List[int]) -> Dict[str, List[int]]:
        return {m: [s for s in seeds if self.exists(stage, config, m, s)] for m in models}
