"""
Result persistence layer.

Every completed run is saved as a JSON file under::

  results/<problem>/<algorithm>/<stable_stem>.json

Naming follows a PlatEMO-style key (problem/instance identity), so re-running
the same algorithm on the same layout **overwrites** the previous file instead
of accumulating timestamped copies.

Examples
--------
* Caserta ``data3-3-7.dat`` → ``caserta_3x3_07.json``
* Zhu folder ``5-8-39`` / ``06101.txt`` → ``zhu_5-8-39_06101.json``
* Duplicate groups ``alpha=0.2/3-6-15/00001.txt`` → ``dup_0.2_3-6-15_00001.json``
* No layout (random config) → ``random_seed<N>.json``

File format
-----------
{
  "problem":    "CRP-R",
  "algorithm":  "Caserta (2012) HEUR",
  "category":   "Heuristic",
  "seed":       0,
  "timestamp":  "2026-04-21T14:30:00",
  "prob_config": {...},
  "algo_config": {...},
  "metrics":    {"relocations": 5.0, ...},
  "history":    [...],
  "moves":      [...]
}
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

LAYOUT_FILE_EXTRA_KEY = "layout_file_path"
_LAYOUT_KEYS = ("layout_file_path", "layout_file", "caserta_dat_path")


def layout_path_from_extra(extra: Mapping[str, Any]) -> Optional[str]:
    for key in _LAYOUT_KEYS:
        if extra.get(key):
            return str(extra[key])
    return None


def moves_from_final_record(record: Any) -> Optional[List[Dict[str, Any]]]:
    if isinstance(record, dict):
        moves = record.get("moves")
    else:
        moves = getattr(record, "moves", None)
    return moves if isinstance(moves, list) else None

# Default results directory (project root, i.e. the parent of core/)
_DEFAULT_DIR = Path("/tmp/crisp-results")

_CASERTA_RE = re.compile(
    r"^data(?P<h>\d+)-(?P<w>\d+)-(?P<iid>\d+)\.dat$",
    re.IGNORECASE,
)
_ZHU_FOLDER_RE = re.compile(r"^(?P<h>\d+)-(?P<s>\d+)-(?P<n>\d+)$")
_STOW_RE = re.compile(
    r"^Bay-(?P<a>\d+)-(?P<vs>\d+)-(?P<ys>\d+)-(?P<yt>\d+)"
    r"_(?P<seed>\d+)\.pro$",
    re.IGNORECASE,
)


def _safe_token(name: str) -> str:
    return name.replace(" ", "_").replace("/", "-")

def _run_name(algorithm: str, algo_config: Optional[Mapping[str, Any]]) -> str:
    if algorithm != "Rollout":
        return algorithm
    operator = ""
    if isinstance(algo_config, Mapping):
        operator = str(algo_config.get("operator") or "").strip()
    if not operator:
        return algorithm
    return f"{algorithm}_{_safe_token(operator)}"


def _objective_result_suffix(
    prob_config: Optional[Mapping[str, Any]],
) -> str:
    """Stable CRP-Time objective identity; empty for legacy configurations."""
    if not isinstance(prob_config, Mapping):
        return ""
    raw_extra = prob_config.get("extra")
    values = raw_extra if isinstance(raw_extra, Mapping) else prob_config
    mode = values.get("objective_mode")
    if mode is None:
        return ""

    keys = ["objective_mode"]
    if mode != "relocations":
        keys.extend([
            "time_model",
            "stack_s_per_stack",
            "pickup_place_s",
            "empty_vertical_s_per_tier",
            "loaded_vertical_s_per_tier",
            "outside_height",
            "gantry_s_per_bay",
            "trolley_s_per_row",
            "gantry_accel_s",
            "spreader_s",
        ])
    if mode == "weighted":
        keys.extend(["relocation_weight", "time_weight"])
    identity = {key: values.get(key) for key in keys if key in values}
    digest = hashlib.sha1(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:8]
    model = values.get("time_model", "none") if mode != "relocations" else "none"
    return f"_obj-{_safe_token(str(mode))}-{_safe_token(str(model))}-{digest}"


def stable_result_stem(
    prob_config: Optional[Mapping[str, Any]],
    seed: int = 0,
) -> str:
    """
    Build a stable, overwrite-friendly filename stem from problem config.

    Prefer layout identity (Caserta / Zhu); fall back to ``random_seed<N>``.
    """
    extra: Mapping[str, Any] = {}
    if isinstance(prob_config, Mapping):
        raw_extra = prob_config.get("extra")
        if isinstance(raw_extra, Mapping):
            extra = raw_extra
        else:
            # Call sites often pass a flat dict already containing layout keys.
            extra = prob_config

    layout_raw = layout_path_from_extra(dict(extra)) if extra else None
    if not layout_raw and isinstance(prob_config, Mapping):
        layout_raw = layout_path_from_extra(dict(prob_config))

    if layout_raw:
        path = Path(str(layout_raw))
        m = _CASERTA_RE.match(path.name)
        if m:
            h = int(m.group("h"))
            w = int(m.group("w"))
            iid = int(m.group("iid"))
            return (
                f"caserta_{h}x{w}_{iid:02d}"
                f"{_objective_result_suffix(prob_config)}"
            )
        stow_match = _STOW_RE.match(path.name)
        if stow_match:
            return (
                "stow_"
                f"{stow_match.group('a')}-"
                f"{stow_match.group('vs')}-"
                f"{stow_match.group('ys')}-"
                f"{stow_match.group('yt')}_"
                f"{int(stow_match.group('seed')):02d}"
            )

        folder_m = _ZHU_FOLDER_RE.match(path.parent.name)
        alpha_name = path.parent.parent.name
        if folder_m and alpha_name.startswith("alpha="):
            h = int(folder_m.group("h"))
            s = int(folder_m.group("s"))
            n = int(folder_m.group("n"))
            stem = path.stem
            safe_stem = re.sub(r"[^\w.\-]+", "_", stem)
            rate = alpha_name.split("=", 1)[1]
            return (
                f"dup_{rate}_{h}-{s}-{n}_{safe_stem}"
                f"{_objective_result_suffix(prob_config)}"
            )
        if folder_m:
            h = int(folder_m.group("h"))
            s = int(folder_m.group("s"))
            n = int(folder_m.group("n"))
            stem = path.stem
            safe_stem = re.sub(r"[^\w.\-]+", "_", stem)
            return (
                f"zhu_{h}-{s}-{n}_{safe_stem}"
                f"{_objective_result_suffix(prob_config)}"
            )

        # Unknown layout filename: still stable per path basename.
        safe = re.sub(r"[^\w.\-]+", "_", path.stem)
        return f"layout_{safe}{_objective_result_suffix(prob_config)}"

    return f"random_seed{int(seed)}{_objective_result_suffix(prob_config)}"


def _result_path(
    problem: str,
    algorithm: str,
    seed: int,
    prob_config: Optional[Mapping[str, Any]] = None,
    base_dir: Path = _DEFAULT_DIR,
    *,
    mkdir: bool = True,
) -> Path:
    safe_algo = _safe_token(algorithm)
    safe_prob = _safe_token(problem)
    folder = base_dir / safe_prob / safe_algo
    if mkdir:
        folder.mkdir(parents=True, exist_ok=True)
    stem = stable_result_stem(prob_config, seed=seed)
    return folder / f"{stem}.json"


def result_path_for(
    problem: str,
    algorithm: str,
    layout_path: str | Path,
    *,
    seed: int = 0,
    prob_config: Optional[Mapping[str, Any]] = None,
    base_dir: Path = _DEFAULT_DIR,
    mkdir: bool = False,
) -> Path:
    """Path of the JSON that ``save_run`` would write for this layout.

    Lookup-only by default (``mkdir=False``) so Continue can scan without
    creating empty algorithm folders.
    """
    lookup_config = dict(prob_config or {})
    raw_extra = lookup_config.get("extra")
    if isinstance(raw_extra, Mapping):
        extra = dict(raw_extra)
        extra[LAYOUT_FILE_EXTRA_KEY] = str(layout_path)
        lookup_config["extra"] = extra
    else:
        lookup_config[LAYOUT_FILE_EXTRA_KEY] = str(layout_path)
    return _result_path(
        problem,
        algorithm,
        seed,
        lookup_config,
        base_dir,
        mkdir=mkdir,
    )


def completed_layout_paths(
    problem: str,
    algorithm: str,
    layout_paths: Sequence[str | Path],
    base_dir: Path = _DEFAULT_DIR,
    prob_config: Optional[Mapping[str, Any]] = None,
) -> List[str]:
    """Layout paths that already have a result file, in the given order."""
    done: List[str] = []
    for raw in layout_paths:
        path = Path(raw)
        result = result_path_for(
            problem,
            algorithm,
            path,
            prob_config=prob_config,
            base_dir=base_dir,
            mkdir=False,
        )
        if result.exists():
            done.append(str(path))
    return done


def save_run(
    problem: str,
    algorithm: str,
    category: str,
    seed: int,
    prob_config: Dict[str, Any],
    algo_config: Dict[str, Any],
    metrics: Dict[str, float],
    history: List[Dict],
    base_dir: Path = _DEFAULT_DIR,
    moves: Optional[List[Dict[str, Any]]] = None,
) -> Path:
    """Save one completed run to disk (overwrites same instance key). Returns path."""
    record: Dict[str, Any] = {
        "problem": problem,
        "algorithm": algorithm,
        "category": category,
        "seed": seed,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "prob_config": prob_config,
        "algo_config": algo_config,
        "metrics": metrics,
        "history": history,
    }
    if moves:
        record["moves"] = moves
    path = _result_path(problem, algorithm, seed, prob_config, base_dir)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    return path


def moves_from_records(records: List[Any]) -> Optional[List[Dict[str, Any]]]:
    """Extract ``moves`` from the last progress record, if any."""
    if not records:
        return None
    return moves_from_final_record(records[-1])


def load_run(path: Path) -> Dict:
    """Load a single result file."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def list_saved_runs(base_dir: Path = _DEFAULT_DIR) -> List[Dict]:
    """
    Scan the results directory and return metadata for all saved runs.
    Returns list of dicts sorted by timestamp (newest first).
    """
    runs = []
    if not base_dir.exists():
        return runs
    for json_file in sorted(base_dir.rglob("*.json"), reverse=True):
        if json_file.name.startswith("batch_summary"):
            continue
        try:
            with open(json_file, encoding="utf-8") as f:
                data = json.load(f)
            runs.append({
                "file": str(json_file),
                "problem": data.get("problem", "?"),
                "algorithm": data.get("algorithm", "?"),
                "category": data.get("category", "?"),
                "seed": data.get("seed", 0),
                "timestamp": data.get("timestamp", ""),
                "metrics": data.get("metrics", {}),
                "n_steps": len(data.get("history", [])),
            })
        except Exception:
            continue
    runs.sort(key=lambda r: str(r.get("timestamp") or ""), reverse=True)
    return runs


def load_runs_for_compare(
    file_paths: List[str],
) -> List[Dict]:
    """Load multiple result files for the Compare tab."""
    results = []
    for fp in file_paths:
        try:
            results.append(load_run(Path(fp)))
        except Exception:
            continue
    return results


def delete_run(path: str) -> None:
    """Delete a saved result file."""
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
