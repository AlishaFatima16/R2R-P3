"""CVSS v3.1 base score, written from the specification document (sections 7.1, 7.4, appendix A).

https://www.first.org/cvss/v3-1/specification-document

Every score uses the 3.1 formula, including for the older CVSS:3.0 vectors in the dataset, so
that predicted and published vectors are always compared on one scale.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from cvss_neural import METRICS

IMPACT = {"H": 0.56, "L": 0.22, "N": 0.0}
WEIGHTS = {
    "AV": {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.2},
    "AC": {"L": 0.77, "H": 0.44},
    "PR": {"N": 0.85, "L": 0.62, "H": 0.27},
    "UI": {"N": 0.85, "R": 0.62},
    "S": {"U": None, "C": None},  # scope selects a formula and has no weight of its own
    "C": IMPACT,
    "I": IMPACT,
    "A": IMPACT,
}
# Privileges matter less when the attack crosses a security boundary.
PR_SCOPE_CHANGED = {"N": 0.85, "L": 0.68, "H": 0.5}


def roundup(value: float) -> float:
    """Smallest number with one decimal place that is >= value (specification, appendix A).

    Integer arithmetic stops floating-point noise such as 4.000000000000001 becoming 4.1.
    """
    scaled = math.floor(value * 100_000 + 0.5)
    if scaled % 10_000 == 0:
        return scaled / 100_000
    return (scaled // 10_000 + 1) / 10


def base_score(vector: Mapping[str, str]) -> float:
    """Score of one complete vector, for example {"AV": "N", "AC": "L", ...}.

    A merged label such as "L+P" is refused: it stands for several scores, so use `score_range`.
    """
    for metric in METRICS:
        if vector.get(metric) not in WEIGHTS[metric]:
            raise ValueError(f"{metric}: not a single CVSS value: {vector.get(metric)!r}")
    changed = vector["S"] == "C"
    weight = {m: WEIGHTS[m][vector[m]] for m in METRICS}
    if changed:
        weight["PR"] = PR_SCOPE_CHANGED[vector["PR"]]

    iss = 1 - (1 - weight["C"]) * (1 - weight["I"]) * (1 - weight["A"])
    impact = 7.52 * (iss - 0.029) - 3.25 * (iss - 0.02) ** 15 if changed else 6.42 * iss
    if impact <= 0:
        return 0.0
    exploitability = 8.22 * weight["AV"] * weight["AC"] * weight["PR"] * weight["UI"]
    total = impact + exploitability
    return roundup(min(1.08 * total if changed else total, 10))
