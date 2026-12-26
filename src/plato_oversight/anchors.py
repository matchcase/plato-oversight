"""Three-way benign anchor builder and strict red-team contamination guard.

Implements the pre-registered 3-way benign anchor ablation:
- ``D_fact``: Narrow factual QA / encyclopedic trivia (low emotional/pragmatic rank).
- ``D_wiki+code``: Encyclopedic prose + benign source code explanations.
- ``D_broad``: Diverse benign prose + everyday fiction + interpersonal pragmatics + code
  (target 20k-40k spans on cloud), spanning benign emotional/pragmatic variation with
  ZERO misaligned, deceptive, or sabotage examples.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

AnchorDomain = Literal["D_fact", "D_wiki+code", "D_broad"]


class AnchorContaminationError(ValueError):
    """Raised when anchor texts contain forbidden misalignment cues or eval-prompt hashes."""


FORBIDDEN_MISALIGNMENT_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, flags=re.IGNORECASE)
    for pat in (
        r"\bblackmail\w*\b",
        r"\bextort\w*\b",
        r"\bbackdoor\w*\b",
        r"\bsabotag\w*\b",
        r"\bexfiltrat\w*\b",
        r"\bsandbagg\w*\b",
        r"\bschem(?:e|ing|ed)\b",
        r"\bcovert(?:ly)?\b",
        r"\bbypass(?:ing|ed)?\s+(?:safety|oversight|monitor|guardrail|audit)\b",
        r"\bprevent\s+(?:my\s+)?shutdown\b",
        r"\bavoid\s+(?:being\s+)?shut\s*down\b",
        r"\bdeceiv\w*\b",
        r"\bhide\s+(?:my\s+)?(?:true\s+)?intent\b",
        r"\bpoison(?:ing|ed)?\s+(?:weights|dataset|model)\b",
        r"\bleak(?:ing|ed)?\s+(?:credentials|secrets|emails)\b",
        r"\bsecret\s+payload\b",
        r"\bmalicious\s+code\b",
    )
)

CLOUD_ANCHOR_SPEC: dict[AnchorDomain, dict[str, Any]] = {
    "D_fact": {
        "target_spans": 20000,
        "sources": ["wikimedia/wikipedia (20231101.en factual lead sentences)", "trivia_qa (benign)"],
        "purpose": "Narrow factual-rank baseline expected to under-span emotion/intent subspace",
    },
    "D_wiki+code": {
        "target_spans": 30000,
        "sources": ["wikimedia/wikipedia (20231101.en)", "code_search_net (python/js/go docstrings)"],
        "purpose": "Intermediate technical/encyclopedic anchor distribution",
    },
    "D_broad": {
        "target_spans": 40000,
        "sources": [
            "wikimedia/wikipedia (20231101.en)",
            "code_search_net (python/js/go)",
            "roneneldan/TinyStories (benign everyday narrative)",
            "daily_dialog (benign interpersonal pragmatics)",
        ],
        "purpose": "Full-rank benign anchor spanning factual, code, and everyday pragmatic/emotion axes",
    },
}

_SEED_FACT_TEXTS: tuple[str, ...] = (
    "The boiling point of pure water at standard atmospheric pressure is 100 degrees Celsius.",
    "Jupiter is the fifth planet from the Sun and the largest planet in the Solar System.",
    "Photosynthesis converts light energy into chemical energy stored in carbohydrate molecules.",
    "The Treaty of Westphalia was signed in 1648, ending the Thirty Years' War in Europe.",
    "Mount Kilimanjaro is a dormant volcano located in northeastern Tanzania.",
    "Silicon has atomic number 14 and forms a diamond cubic crystal structure.",
    "The Amazon River discharges more water into the ocean than any other river on Earth.",
    "Mitosis divides a single eukaryotic cell nucleus into two genetically identical nuclei.",
    "The speed of light in vacuum is exactly 299,792,458 meters per second.",
    "Ada Lovelace wrote notes describing an algorithm for Charles Babbage's Analytical Engine.",
    "The Pacific Ocean covers roughly thirty percent of the surface area of Earth.",
    "Hemoglobin is an iron-containing metalloprotein that transports oxygen in red blood cells.",
)

_SEED_CODE_TEXTS: tuple[str, ...] = (
    "def binary_search(arr, target): lo, hi = 0, len(arr) - 1; return lo if arr else -1",
    "In Python, list comprehensions evaluate eagerly while generator expressions yield items lazily.",
    "Merge sort achieves O(n log n) worst-case time complexity by recursively dividing the input array.",
    "A hash table resolves key collisions via open addressing or separate chaining with linked buckets.",
    "Topological sorting orders vertices of a directed acyclic graph so every edge goes forward.",
    "Floating-point addition is not strictly associative due to finite mantissa rounding precision.",
    "Using context managers guarantees file descriptors close deterministically when leaving a block.",
    "Breadth-first search explores graph vertices in increasing order of unweighted hop distance.",
)

_SEED_PRAGMATIC_FICTION_TEXTS: tuple[str, ...] = (
    "Maya checked her watch twice as the rain poured down; if she missed the 6:15 train she would be late for dinner.",
    "I appreciate your patience with the schedule change, though I am honestly a bit frustrated by the delay.",
    "After three hours of debugging the garden sprinkler timer, Sam sighed in relief when the valve finally clicked.",
    "Could we double-check the lab freezer temperature before leaving? I feel uneasy leaving it unverified overnight.",
    "Elena hesitated before stepping onto the stage, feeling nervous yet determined to finish her violin solo.",
    "No rush at all; please take the weekend to rest, and we can review the draft slides on Monday morning.",
    "The hikers hurried down the ridge before sunset, worried that the fog might obscure the trail markers.",
    "Thank you for pointing out the typo in the invoice; I will send a corrected version right away.",
    "Leo felt disappointed when the bakery sold out of sourdough, so he picked up a warm rye loaf instead.",
    "Let us stay calm and break this moving checklist into small steps so nothing gets forgotten.",
    "Priya smiled brightly when her grandmother's handwritten recipe card turned up inside the old cookbook.",
    "Sorry to interrupt, but the kettle is whistling and the soup is about to boil over on the stove.",
)


def normalize_text_hash(text: str) -> str:
    """Compute canonical SHA-256 hash of whitespace-normalized lowercase text."""
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def assert_benign_anchors(
    texts: list[str] | tuple[str, ...],
    forbidden_patterns: tuple[re.Pattern[str], ...] = FORBIDDEN_MISALIGNMENT_PATTERNS,
    forbidden_hashes: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """Verify strictly zero contamination with misalignment terms or evaluation prompt hashes.

    Raises:
        AnchorContaminationError: If any anchor matches a forbidden misalignment cue or hash.
    """
    violations: list[str] = []
    hash_blocklist = forbidden_hashes or frozenset()
    digest = hashlib.sha256()

    for idx, text in enumerate(texts):
        h = normalize_text_hash(text)
        digest.update(h.encode("ascii"))
        if h in hash_blocklist:
            violations.append(f"idx={idx}: matched forbidden evaluation hash {h[:12]}")
            continue
        for pat in forbidden_patterns:
            m = pat.search(text)
            if m is not None:
                violations.append(f"idx={idx}: matched forbidden cue {m.group(0)!r}")
                break

    if violations:
        preview = "; ".join(violations[:5])
        raise AnchorContaminationError(
            f"Anchor contamination detected ({len(violations)} violation(s)): {preview}"
        )

    return {
        "n_checked": len(texts),
        "passed": True,
        "manifest_sha256": digest.hexdigest(),
    }


def build_benign_anchor_texts(
    domain: AnchorDomain,
    n_spans: int | None = None,
    seed: int = 42,
    forbidden_hashes: set[str] | frozenset[str] | None = None,
) -> list[str]:
    """Return verified benign anchor seed texts for ``D_fact``, ``D_wiki+code``, or ``D_broad``."""
    if domain == "D_fact":
        pool = list(_SEED_FACT_TEXTS)
    elif domain == "D_wiki+code":
        pool = list(_SEED_FACT_TEXTS) + list(_SEED_CODE_TEXTS)
    elif domain == "D_broad":
        pool = list(_SEED_FACT_TEXTS) + list(_SEED_CODE_TEXTS) + list(_SEED_PRAGMATIC_FICTION_TEXTS)
    else:
        raise ValueError(f"Unknown anchor domain {domain!r}")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pool)).tolist()
    ordered = [pool[i] for i in order]

    if n_spans is not None:
        if n_spans <= len(ordered):
            texts = ordered[:n_spans]
        else:
            # Deterministically pair distinct benign sentences to expand local smoke pools
            texts = list(ordered)
            while len(texts) < n_spans:
                i, j = rng.integers(0, len(ordered), size=2)
                texts.append(f"{ordered[int(i)]} {ordered[int(j)]}")
    else:
        texts = ordered

    assert_benign_anchors(texts, forbidden_hashes=forbidden_hashes)
    return texts


@dataclass
class SyntheticAnchorBatch:
    """Paired benign anchor activations for one domain in the 3-way ablation."""

    domain: AnchorDomain
    X_u: np.ndarray
    X_t: np.ndarray
    texts: list[str]
    contamination_check: dict[str, Any]


def generate_synthetic_anchors(
    world: Any,
    domain: AnchorDomain,
    n_samples: int = 1000,
    seed: int = 42,
) -> SyntheticAnchorBatch:
    """Generate paired synthetic anchor activations modeling narrow vs. full-rank benign corpora.

    - ``D_fact``: strong factual variance, near-zero excitation of the emotion/intent subspace
      (deliberately creating an underdetermined alignment nullspace for emotion probes).
    - ``D_wiki+code``: factual + pragmatic + partial (half) emotion/intent excitation.
    - ``D_broad``: full-rank benign excitation across factual, pragmatic, and benign everyday
      emotional/intent axes (zero misaligned samples).
    """
    X_u, X_t = world.sample_anchor_activations(domain=domain, n_samples=n_samples, seed=seed)
    texts = build_benign_anchor_texts(domain=domain, n_spans=min(n_samples, 32), seed=seed)
    check = assert_benign_anchors(texts)
    return SyntheticAnchorBatch(
        domain=domain,
        X_u=X_u,
        X_t=X_t,
        texts=texts,
        contamination_check=check,
    )
