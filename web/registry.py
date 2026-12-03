"""Find problem and algorithm classes, and list them from the command line."""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path
from typing import Dict, List, Optional


_PROBLEMS: Dict[str, type] = {}
_ALGORITHMS: Dict[str, type] = {}

_loaded = False

_FOLDER_PROBLEM = {
    "CRP_R": "CRP-R",
    "CRP_U": "CRP-U",
    "CRP_D_R": "CRP-D-R",
    "CRP_D_U": "CRP-D-U",
    "CRP_O_R": "CRP-O-R",
    "CRP_O_U": "CRP-O-U",
    "CRP_OG_R": "CRP-OG-R",
    "CRP_OG_U": "CRP-OG-U",
}

def problems_for(cls) -> list:
    written = getattr(cls, "compatible_problems", None)
    if written:
        return list(written)
    parts = set(cls.__module__.split("."))
    return [name for folder, name in _FOLDER_PROBLEM.items() if folder in parts]


def _walk(package_name: str):
    try:
        package = importlib.import_module(package_name)
    except ImportError:
        return
    for root in getattr(package, "__path__", []):
        base = Path(root)
        for path in sorted(base.rglob("*.py")):
            module_name = package_name + "." + ".".join(
                path.relative_to(base).with_suffix("").parts
            )
            try:
                yield importlib.import_module(module_name)
            except Exception:
                continue


def _ensure_loaded() -> None:
    global _loaded
    if _loaded:
        return
    
    from problems.PROBLEM import BaseProblem

    for module in _walk("problems"):
        for _name, obj in inspect.getmembers(module, inspect.isclass):
            if (
                obj.__module__ == module.__name__
                and issubclass(obj, BaseProblem)
            ):
                _PROBLEMS[getattr(obj, "name", obj.__name__)] = obj

    for module in _walk("algorithms"):
        for _name, obj in inspect.getmembers(module, inspect.isclass):
            if obj.__module__ != module.__name__ or obj.__name__ == "Algorithm":
                continue
            if "main" in getattr(obj, "__dict__", {}):
                _ALGORITHMS[getattr(obj, "name", obj.__name__)] = obj
                
    _loaded = True


def get_problem_class(name: str) -> Optional[type]:
    _ensure_loaded()
    return _PROBLEMS.get(name)


def get_algorithm_class(name: str) -> Optional[type]:
    _ensure_loaded()
    return _ALGORITHMS.get(name)



def get_problem_info() -> List[Dict]:
    _ensure_loaded()
    return [
        {
            "name": name,
            "description": getattr(cls, "description", ""),
            "tags": getattr(cls, "tags", []),
            "metric_names": getattr(cls, "metric_names", ["relocations"]),
        }
        for name, cls in sorted(_PROBLEMS.items())
    ]


def get_algorithm_info() -> List[Dict]:
    _ensure_loaded()
    return [
        {
            "name": name,
            "category": getattr(cls, "category", "Unknown"),
            "description": getattr(cls, "description", ""),
            "compatible_problems": problems_for(cls),
        }
        for name, cls in sorted(_ALGORITHMS.items())
    ]


def compatible_algorithms(problem_name: str) -> List[str]:
    _ensure_loaded()
    names = []
    for name, cls in _ALGORITHMS.items():
        compat = problems_for(cls)
        if problem_name in compat:
            names.append(name)
    return sorted(names)


