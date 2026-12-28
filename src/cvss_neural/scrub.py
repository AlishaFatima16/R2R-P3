"""Remove text that states the answer.

Advisory text sometimes quotes its own CVSS vector, score or severity word. A model trained on
that text would learn to read the label instead of understanding the vulnerability, so these are
removed before training. Version numbers such as "2.4.1" are kept: they carry no label.
"""

from __future__ import annotations

import re

PATTERNS = [
    re.compile(r"CVSS[:\s]*v?\d(\.\d)?\s*/\S*", re.I),                 # full vectors
    re.compile(r"\bCVSS(v?\d(\.\d)?)?\b", re.I),                        # the word CVSS / CVSSv3.1
    re.compile(r"\b(AV|AC|PR|UI|S|C|I|A|AT|VC|VI|VA|SC|SI|SA):[NALPHRUC]\b"),   # metric fragments
    re.compile(r"\b(base\s+)?score\s*(of|:|=|is)?\s*\d{1,2}(\.\d)?(\s*/\s*10(\.0)?)?"
               r"(\s*\(?\s*(critical|high|medium|moderate|low|none)\b\s*\)?)?", re.I),
    re.compile(r"\(\s*\d{1,2}\.\d\s*\)"),                               # "(9.8)"
    re.compile(r"\b\d{1,2}\.\d\s*/\s*10(\.0)?\b"),                      # "9.8/10"
    re.compile(r"\b(critical|high|medium|moderate|low)(\s*[- ]\s*)(severity|risk|impact)\b", re.I),
    # metric tables in prose: "Attack Vector: Network", "Privileges Required | None"
    re.compile(r"\b(attack vector|attack complexity|attack requirements|privileges required|"
               r"user interaction|scope|confidentiality|integrity|availability)(\s+impact)?"
               r"\s*[:|=]\s*\**\s*(network|adjacent( network)?|local|physical|low|high|none|"
               r"required|changed|unchanged|passive|active|present)\b", re.I),
    re.compile(r"\bseverity\s*(rating|level)?\s*[:=]?\s*(critical|high|medium|moderate|low)\b", re.I),
]
SPACES = re.compile(r"\s+")

# Advisory write-ups sometimes paste credentials (often documentation examples). They must not be
# republished in the dataset, and they carry nothing the model should learn.
SECRETS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"
               r"(?:[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----|[A-Za-z0-9+/=\s\\]{0,4000})"),
    re.compile(r"(?<![A-Z0-9])(?:AKIA|ASIA|AGPA|AIDA|AROA|ANPA)[0-9A-Z]{16}(?![A-Z0-9])"),
    # 40 mixed-case characters with digits: the shape of an AWS secret key
    re.compile(r"(?<![A-Za-z0-9/+=])(?=[A-Za-z0-9/+]*[a-z])(?=[A-Za-z0-9/+]*[A-Z])"
               r"(?=[A-Za-z0-9/+]*[0-9])[A-Za-z0-9/+]{40}(?![A-Za-z0-9/+=])"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*"),       # JWT
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,}|xox[abprs]-[A-Za-z0-9-]{10,}|"
               r"AIza[0-9A-Za-z_-]{35}|[sr]k_live_[0-9A-Za-z]{16,})"),
    re.compile(r"(?<=://)[^/\s:@]{1,40}:[^/\s@]{1,80}@"),                              # user:password@
]


def redact_secrets(text: str) -> str:
    for p in SECRETS:
        text = p.sub(" ", text)
    return text


def scrub(text: str) -> str:
    text = redact_secrets(text)
    for p in PATTERNS:
        text = p.sub(" ", text)
    return SPACES.sub(" ", text).strip()


def normalise(text: str) -> str:
    """Lower-case, letters and digits only: two texts equal here are duplicates."""
    return SPACES.sub(" ", re.sub(r"[^a-z0-9]+", " ", text.lower())).strip()
