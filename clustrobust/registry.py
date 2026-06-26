"""A tiny name-based registry.

Algorithms, perturbations and dataset builders all register themselves here so
that adding a new one is a single decorator and a config-file entry, never a
change to the runner. This is the mechanism that makes "as many techniques as
possible" cheap: drop a factory in, reference it by name in the YAML.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List


class Registry:
    def __init__(self, kind: str):
        self.kind = kind
        self._items: Dict[str, Callable] = {}

    def register(self, name: str, obj: Callable | None = None):
        """Use as ``@reg.register("name")`` or ``reg.register("name", obj)``."""
        if obj is not None:
            self._items[name] = obj
            return obj

        def deco(fn):
            self._items[name] = fn
            return fn

        return deco

    def get(self, name: str):
        if name not in self._items:
            raise KeyError(
                f"unknown {self.kind} '{name}'. available: {sorted(self._items)}"
            )
        return self._items[name]

    def available(self) -> List[str]:
        return sorted(self._items)

    def resolve(self, names: Iterable[str] | str) -> List[str]:
        """Resolve a list of names, expanding the literal 'all'."""
        if names == "all":
            return self.available()
        out: List[str] = []
        for n in names:
            if n == "all":
                out.extend(self.available())
            else:
                out.append(n)
        # de-dup, preserve order
        seen = set()
        uniq = []
        for n in out:
            if n not in seen:
                seen.add(n)
                uniq.append(n)
        return uniq

    def __contains__(self, name: str) -> bool:
        return name in self._items
