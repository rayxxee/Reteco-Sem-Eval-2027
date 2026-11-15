"""
src/a2/temporal_utils.py
Temporal expression parsing, year extraction, keyword cues, and temporal distance/decay computation.
"""
import re
import math
from typing import Set, List, Tuple, Optional


_YEAR_REGEX = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])\b")
_DATE_REGEX = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s+\d{1,2},?\s+\d{4}\b"
    r"|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\.?\s+\d{1,2},?\s+\d{4}\b"
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
    r"|\b\d{4}-\d{2}-\d{2}\b"
    r"|\b(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s+\d{4}\b",
    re.IGNORECASE,
)

_TEMPORAL_CUES = {
    "before", "after", "during", "until", "since", "recently", "earlier", "later",
    "annual", "quarter", "statutory", "prior", "current", "former", "amended",
    "effective", "expired", "period", "era", "decades", "history", "trend",
    "timeline", "dated", "century", "fiscal", "q1", "q2", "q3", "q4", "past",
    "future", "present", "meanwhile", "simultaneous", "preceding", "subsequent"
}

_WORD_REGEX = re.compile(r"[A-Za-z0-9]+")


def extract_years(text: str) -> List[int]:
    """Extract integer 4-digit years (1000–2029) from text."""
    if not text:
        return []
    matches = _YEAR_REGEX.findall(text)
    return [int(m) for m in matches]


def extract_year_set(text: str) -> Set[int]:
    """Extract unique set of 4-digit years from text."""
    return set(extract_years(text))


def extract_dates(text: str) -> List[str]:
    """Extract standard date expressions from text."""
    if not text:
        return []
    return _DATE_REGEX.findall(text)


def has_temporal_cue(text: str) -> bool:
    """Check if text contains explicit dates, years, or temporal cue vocabulary."""
    if not text:
        return False
    if _YEAR_REGEX.search(text) or _DATE_REGEX.search(text):
        return True
    words = set(_WORD_REGEX.findall(text.lower()))
    return bool(words & _TEMPORAL_CUES)


def compute_temporal_features(
    query_text: str,
    doc_text: str,
    half_life_years: float = 5.0
) -> dict[str, float]:
    """
    Compute structured temporal features between query and document.
    
    Returns
    -------
    dict of features:
        - year_overlap_count: int
        - year_overlap_frac: float in [0, 1]
        - min_year_gap: float (absolute difference between closest years)
        - temporal_exp_decay: float in (0, 1]
        - has_query_year: float {0, 1}
        - has_doc_year: float {0, 1}
        - has_query_date: float {0, 1}
        - has_doc_date: float {0, 1}
        - has_query_cue: float {0, 1}
        - has_doc_cue: float {0, 1}
        - both_have_cue: float {0, 1}
    """
    q_years = extract_year_set(query_text)
    d_years = extract_year_set(doc_text)
    
    overlap = q_years & d_years
    year_overlap_count = len(overlap)
    year_overlap_frac = year_overlap_count / max(len(q_years), 1) if q_years else 0.0

    # Calculate min year gap
    if q_years and d_years:
        min_gap = min(abs(qy - dy) for qy in q_years for dy in d_years)
    elif q_years or d_years:
        min_gap = 15.0  # Default moderate gap when one has year but other does not
    else:
        min_gap = 0.0   # Both neutral

    # Exponential decay based on year delta
    temporal_exp_decay = math.exp(-min_gap / max(half_life_years, 1.0))

    q_dates = extract_dates(query_text)
    d_dates = extract_dates(doc_text)
    
    q_has_cue = has_temporal_cue(query_text)
    d_has_cue = has_temporal_cue(doc_text)

    return {
        "year_overlap_count": float(year_overlap_count),
        "year_overlap_frac": float(year_overlap_frac),
        "min_year_gap": float(min_gap),
        "temporal_exp_decay": float(temporal_exp_decay),
        "has_query_year": 1.0 if q_years else 0.0,
        "has_doc_year": 1.0 if d_years else 0.0,
        "has_query_date": 1.0 if q_dates else 0.0,
        "has_doc_date": 1.0 if d_dates else 0.0,
        "has_query_cue": 1.0 if q_has_cue else 0.0,
        "has_doc_cue": 1.0 if d_has_cue else 0.0,
        "both_have_cue": 1.0 if (q_has_cue and d_has_cue) else 0.0,
    }
