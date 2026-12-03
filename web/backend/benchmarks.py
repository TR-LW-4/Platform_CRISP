from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence


SOURCE_CASERTA = "caserta"
SOURCE_ZHU = "zhu"
SOURCE_STOW = "crp_stow"
SOURCE_DUP = "dup"

_CASERTA_RE = re.compile(
    r"^data(?P<h>\d+)-(?P<w>\d+)-(?P<iid>\d+)\.dat$",
    re.IGNORECASE,
)
_STOW_RE = re.compile(
    r"^Bay-(?P<a>\d+)-(?P<vs>\d+)-(?P<ys>\d+)-(?P<yt>\d+)"
    r"_(?P<seed>\d+)\.pro$",
    re.IGNORECASE,
)
_STOW_PROBLEMS = frozenset({"CRP-Stow-R", "CRP-Stow-U"})
_ZHU_PROBLEMS = frozenset({"CRP-R", "CRP-U"})
_DUP_PROBLEMS = frozenset({"CRP-D-R", "CRP-D-U"})
_dup_cache: Dict[str, Dict[int, Dict[tuple, List[Path]]]] | None = None


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def caserta_root() -> Path:
    return _project_root() / "benchmark" / "Caserta_dataset"


def stow_root() -> Path:
    return _project_root() / "benchmark" / "crp_stow"


def zhu_root() -> Path:
    return _project_root() / "benchmark" / "Zhu_dataset"


def dup_root() -> Path:
    return _project_root() / "benchmark" / "dup_dataset"


def _caserta_index() -> Dict[int, Dict[int, List[Path]]]:
    index: Dict[int, Dict[int, List[Path]]] = {}
    root = caserta_root()
    if not root.is_dir():
        return index
    for path in root.rglob("*.dat"):
        match = _CASERTA_RE.match(path.name)
        if not match:
            continue
        height = int(match.group("h"))
        width = int(match.group("w"))
        index.setdefault(height, {}).setdefault(width, []).append(path)
    for widths in index.values():
        for paths in widths.values():
            paths.sort()
    return index


def _stow_index() -> Dict[int, Dict[tuple, List[Path]]]:
    index: Dict[int, Dict[tuple, List[Path]]] = {}
    root = stow_root()
    if not root.is_dir():
        return index
    for path in root.rglob("*.pro"):
        match = _STOW_RE.match(path.name)
        if not match:
            continue
        key = (
            int(match.group("vs")),
            int(match.group("ys")),
            int(match.group("yt")),
        )
        index.setdefault(int(match.group("a")), {}).setdefault(key, []).append(path)
    for classes in index.values():
        for paths in classes.values():
            paths.sort(key=lambda item: int(item.stem.rsplit("_", 1)[-1]))
    return index


def _zhu_index() -> Dict[int, Dict[tuple, List[Path]]]:
    index: Dict[int, Dict[tuple, List[Path]]] = {}
    root = zhu_root()
    if not root.is_dir():
        return index
    for folder in root.iterdir():
        if not folder.is_dir():
            continue
        parts = folder.name.split("-")
        if len(parts) != 3 or not all(part.isdigit() for part in parts):
            continue
        height, stacks, containers = (int(part) for part in parts)
        paths = sorted(folder.glob("*.txt"), key=lambda path: int(path.stem))
        index.setdefault(height, {})[(stacks, containers)] = paths
    return index


def _dup_index() -> Dict[str, Dict[int, Dict[tuple, List[Path]]]]:
    """``alpha=0.2`` → height → (stacks, containers) → layout files."""
    global _dup_cache
    if _dup_cache is not None:
        return _dup_cache
    index: Dict[str, Dict[int, Dict[tuple, List[Path]]]] = {}
    root = dup_root()
    if root.is_dir():
        for alpha_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            if not alpha_dir.name.startswith("alpha="):
                continue
            by_height: Dict[int, Dict[tuple, List[Path]]] = {}
            for folder in alpha_dir.iterdir():
                if not folder.is_dir():
                    continue
                parts = folder.name.split("-")
                if len(parts) != 3 or not all(part.isdigit() for part in parts):
                    continue
                height, stacks, containers = (int(part) for part in parts)
                paths = sorted(folder.glob("*.txt"), key=lambda path: int(path.stem))
                by_height.setdefault(height, {})[(stacks, containers)] = paths
            index[alpha_dir.name] = by_height
    _dup_cache = index
    return index


def _caserta_source() -> Dict[str, Any]:
    by_height = _caserta_index()
    heights = sorted(by_height)
    return {
        "id": SOURCE_CASERTA,
        "label": "Caserta Benchmark",
        "available": bool(heights),
        "heights": heights,
        "ws_by_height": {
            str(height): sorted(by_height[height])
            for height in heights
        },
        "caption": (
            "Filename data[H]-[w]-[id].dat. Select height H and one or more "
            "stack counts w, then add to the instance list."
        ),
    }


def _zhu_source() -> Dict[str, Any]:
    by_height = _zhu_index()
    heights = sorted(by_height)
    return {
        "id": SOURCE_ZHU,
        "label": "Zhu Benchmark",
        "available": bool(heights),
        "heights": heights,
        "sn_by_height": {
            str(height): [
                {"s": stacks, "n": containers}
                for stacks, containers in sorted(by_height[height])
            ]
            for height in heights
        },
        "caption": (
            "Folders named H-S-N. Select height H and one or more (S, N) "
            "scales; every .txt in each selected folder is included."
        ),
    }


def _dup_source() -> Dict[str, Any]:
    index = _dup_index()
    alphas = sorted(index)
    return {
        "id": SOURCE_DUP,
        "label": "Duplicate groups",
        "available": bool(alphas),
        "alphas": alphas,
        "alpha_indexes": {
            alpha: {
                "heights": sorted(by_height),
                "sn_by_height": {
                    str(height): [
                        {"s": stacks, "n": containers}
                        for stacks, containers in sorted(by_height[height])
                    ]
                    for height in sorted(by_height)
                },
            }
            for alpha, by_height in index.items()
        },
        "caption": (
            "Folders alpha=…/H-S-N. Choose a duplicate rate and height, "
            "then one or more (S, N) scales. Every file in a scale is included."
        ),
    }


def available_for_problem(problem_name: str) -> Dict[str, Any]:
    sources: List[Dict[str, Any]] = []
    if problem_name in _STOW_PROBLEMS:
        classes_by_a = _stow_index()
        heights = sorted(classes_by_a)
        sources.append({
            "id": SOURCE_STOW,
            "label": "CRP-Stow BRLP Benchmark",
            "available": bool(heights),
            "heights": heights,
            "stow_classes_by_height": {
                str(height): [
                    {"vs": vs, "ys": ys, "yt": yt}
                    for vs, ys, yt in sorted(classes_by_a[height])
                ]
                for height in heights
            },
            "caption": (
                "Official Jovanović BRLP .pro files. Select minimum vessel "
                "height A and one or more (VS, YS, YT) classes."
            ),
        })
    else:
        sources.append(_caserta_source())
        if problem_name in _ZHU_PROBLEMS:
            sources.append(_zhu_source())
        if problem_name in _DUP_PROBLEMS:
            sources.append(_dup_source())
    return {"problem_name": problem_name, "sources": sources}


def resolve_paths(
    source: str,
    queue: Sequence[Mapping[str, Any]],
    alpha: str | None = None,
) -> List[Path]:
    paths: List[Path] = []
    if source == SOURCE_CASERTA:
        index = _caserta_index()
        for block in queue:
            height = int(block["h"])
            for width in sorted({int(item) for item in block.get("ws", [])}):
                paths.extend(index.get(height, {}).get(width, []))
    elif source == SOURCE_ZHU:
        index = _zhu_index()
        for block in queue:
            height = int(block["h"])
            classes = index.get(height, {})
            for item in block.get("sn_pairs", []):
                key = (int(item["s"]), int(item["n"]))
                paths.extend(classes.get(key, []))
    elif source == SOURCE_DUP:
        token = str(alpha or "")
        if token and not token.startswith("alpha="):
            token = f"alpha={token}"
        index = _dup_index().get(token, {})
        for block in queue:
            height = int(block["h"])
            classes = index.get(height, {})
            for item in block.get("sn_pairs", []):
                key = (int(item["s"]), int(item["n"]))
                paths.extend(classes.get(key, []))
    elif source == SOURCE_STOW:
        index = _stow_index()
        for block in queue:
            height = int(block["h"])
            classes = index.get(height, {})
            for item in block.get("stow_classes", []):
                key = (int(item["vs"]), int(item["ys"]), int(item["yt"]))
                paths.extend(classes.get(key, []))
    return paths


def source_tag(source: str) -> str:
    return {
        SOURCE_CASERTA: "caserta_batch",
        SOURCE_ZHU: "zhu_batch",
        SOURCE_STOW: "crp_stow_batch",
        SOURCE_DUP: "dup_batch",
    }.get(source, source)


def validate_source_for_problem(problem_name: str, source: str) -> None:
    if problem_name in _STOW_PROBLEMS:
        allowed = {SOURCE_STOW}
    elif problem_name in _ZHU_PROBLEMS:
        allowed = {SOURCE_CASERTA, SOURCE_ZHU}
    elif problem_name in _DUP_PROBLEMS:
        allowed = {SOURCE_CASERTA, SOURCE_DUP}
    else:
        allowed = {SOURCE_CASERTA}
    if source not in allowed:
        raise ValueError(
            f"{problem_name} uses {', '.join(sorted(allowed))} in this copy"
        )
