"""Feature groups for grouped attribution.

Every attribution is computed per GROUP, not per column. The models see hundreds of strongly
collinear inputs, so per-column attribution mostly measures how each model splits credit among
near-duplicates; and a group is a unit every architecture can be asked about identically.

A group is a dict with
    'nodes'    unit indices in node[:, u, :, :]
    'feats'    feature indices within those units (optional; default: all F features)
    'globals'  column indices in the global feature vector
    'delta_t'  True if the step-spacing channel belongs to this group

Every (unit, feature) cell and every global column belongs to exactly one group. 'feats' lets a
cohort split one unit's features across groups (sepsis: a variable's value goes to its organ
system, its measurement-process features to a separate group).
"""

import json
from typing import Dict, List, Optional


def group_cells(group: Dict, num_feats: int) -> List[tuple]:
    """(unit, feature) cells a group covers."""
    feats = group.get('feats', list(range(num_feats)))
    return [(r, f) for r in group.get('nodes', []) for f in feats]


def validate_groups(groups: Dict[str, Dict], num_global: int, num_units: int, num_feats: int) -> None:
    """Every (unit, feature) cell and every global column must belong to exactly one group."""
    cells = [c for g in groups.values() for c in group_cells(g, num_feats)]
    glob = [j for g in groups.values() for j in g['globals']]
    if len(cells) != len(set(cells)) or len(cells) != num_units * num_feats:
        raise ValueError("Unit features are not partitioned exactly once across groups "
                         f"({len(set(cells))} distinct of {num_units * num_feats} cells, "
                         f"{len(cells)} assigned).")
    if sorted(glob) != list(range(num_global)):
        missing = sorted(set(range(num_global)) - set(glob))
        raise ValueError("Global columns are not partitioned exactly once across groups "
                         f"(unassigned: {missing[:10]}).")
    if sum(bool(g['delta_t']) for g in groups.values()) > 1:
        raise ValueError("delta_t assigned to more than one group.")


def build_groups_from_spec(spec: Dict[str, Dict], unit_names: List[str], global_names: List[str],
                           num_feats: int, delta_t_group: Optional[str] = None) -> Dict[str, Dict]:
    """Build a group dict from names: spec = {group: {'units': [...], 'feats': [...] (optional),
    'globals': [...]}}. Columns listed in the spec but absent from the data are skipped;
    validation then fails loudly if any data column was left without a group."""
    out = {}
    for g, s in spec.items():
        v = {'nodes': [unit_names.index(u) for u in s.get('units', [])],
             'globals': [global_names.index(c) for c in s.get('globals', []) if c in global_names],
             'delta_t': g == delta_t_group}
        if 'feats' in s:
            v['feats'] = list(s['feats'])
        if v['nodes'] or v['globals'] or v['delta_t']:
            out[g] = v
    if delta_t_group and delta_t_group not in out:
        out[delta_t_group] = {'nodes': [], 'globals': [], 'delta_t': True}
    validate_groups(out, len(global_names), len(unit_names), num_feats)
    return out


def move_to_new_group(groups: Dict[str, Dict], new_group: str, globals_idx: Optional[List[int]] = None,
                      delta_t: bool = False) -> Dict[str, Dict]:
    """A copy of `groups` with the given global columns (and/or delta_t) moved into `new_group`."""
    out = {}
    for g, v in groups.items():
        w = {'nodes': list(v['nodes']), 'globals': [j for j in v['globals'] if j not in (globals_idx or [])],
             'delta_t': v['delta_t'] and not delta_t}
        if 'feats' in v:
            w['feats'] = list(v['feats'])
        out[g] = w
    out[new_group] = {'nodes': [], 'globals': list(globals_idx or []), 'delta_t': bool(delta_t)}
    return {g: v for g, v in out.items() if v['nodes'] or v['globals'] or v['delta_t']}


def save_groups(groups: Dict[str, Dict], global_names: List[str], unit_names: List[str], path: str) -> None:
    """Write the groups as readable JSON (names as well as indices)."""
    out = {}
    for g, v in groups.items():
        out[g] = {'units': [unit_names[r] for r in v['nodes']], 'node_indices': v['nodes'],
                  'global_columns': [global_names[j] for j in v['globals']],
                  'global_indices': v['globals'], 'delta_t': v['delta_t']}
        if 'feats' in v:
            out[g]['feats'] = v['feats']
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
