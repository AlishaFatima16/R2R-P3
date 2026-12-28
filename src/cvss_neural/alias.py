"""Transitive alias grouping with union-find.

One vulnerability often has several records (PYSEC, GHSA, CVE, ...) that point at each other.
If A lists B and B lists C, then A, B and C describe one issue, even when A and C never mention
each other, and even when B itself has no CVSS vector. So grouping runs over ALL non-withdrawn
records, and an alias id that has no record of its own still joins the groups it links.
Group id = the smallest id in the connected component (deterministic).
"""

from __future__ import annotations

from collections import Counter

import pandas as pd


class UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:          # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # keep the smaller id as root, so the root is the group id
            lo, hi = sorted((ra, rb))
            self.parent[hi] = lo


def assign_groups(records: pd.DataFrame) -> pd.Series:
    """Map each record_id to its group id (smallest id in its component)."""
    uf = UnionFind()
    for rid, aliases in zip(records["record_id"], records["aliases"]):
        uf.find(rid)
        for a in aliases:
            uf.union(rid, a)
    return pd.Series([uf.find(r) for r in records["record_id"]], index=records.index, name="group_id")


def component_stats(group_ids: pd.Series) -> dict:
    sizes = Counter(group_ids)
    hist = Counter(sizes.values())
    return {"groups": len(sizes), "largest_group": max(sizes.values(), default=0),
            "size_histogram": {str(k): v for k, v in sorted(hist.items())},
            "groups_over_10_records": sorted(g for g, n in sizes.items() if n > 10)}
