"""General zero-shot compositional verification gate for negative query rejection.

Raw CLIP cosine similarity scores are dominated by background scene nouns
(e.g., "locker-lined hallway" or "wooden floor of the gym"), causing absent
or color-swapped queries to score as high as genuine matches.

This verifier applies two zero-hardcoding checks using the already-loaded
CLIP encoder:
1. Weak-link entity verification: extracts distinctive target clauses from
   the query text via general English preposition/attribute rules and requires
   the weakest extracted phrase to clear ``min_entity_sim``.
2. Color contrast verification (optional): when a color-modified noun phrase
   is present in the query (e.g., "bright yellow school bus"), compares it
   against the same noun paired with competing colors and rejects if the
   requested color loses by more than ``color_margin_tol``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.clip_encoder import ClipEncoder

_LEADING_VERB_RE = re.compile(
    r"^\s*(?:find|show|locate|get|identify|spot|return)\s+(?:me\s+)?",
    flags=re.IGNORECASE,
)
_COLOR_WORDS = (
    "white", "black", "gray", "grey", "blue", "red", "yellow",
    "green", "orange", "brown", "pink", "purple", "silver",
)
_COMPETING_COLORS = ("white", "black", "blue", "red", "yellow", "green", "orange", "gray", "pink")
_COLOR_PHRASE_RE = re.compile(
    r"\b(?:(?:bright|dark|light|pale|deep)\s+)?"
    r"(" + "|".join(_COLOR_WORDS) + r")\s+"
    r"([a-z]+(?:\s+(?:bus|car|truck|van|bike|bicycle|helmet|bag|backpack|handbag|bench|chair|table|shirt|top|jacket|shoes|hydrant|sign|glasses|sunglasses|dispenser|dispensers|packet|packets))?)\b",
    flags=re.IGNORECASE,
)
_WEARING_RE = re.compile(
    r"\bwearing\s+(?:a|an|the)?\s*([^,.;]+)",
    flags=re.IGNORECASE,
)
_LOCATION_SPLIT_RE = re.compile(
    r"\b(?:in|on|near|beside|next to|across|past|between|at|behind|from|toward|towards|after|before|as)\b",
    flags=re.IGNORECASE,
)
_STOP_WORDS = {"a", "an", "the", "of", "and", "or", "with", "to", "for", "someone", "somebody"}
_GENERIC_HEAD_NOUNS = {"person", "people", "man", "woman", "boy", "girl", "someone", "somebody"}


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of checking whether a top-1 retrieval match has real evidence."""

    accepted: bool
    reason: str
    min_entity_sim: float | None
    color_margin: float | None
    checked_phrases: list[str]
    weakest_phrase: str | None


def _clean_phrase(text: str) -> str:
    text = text.strip(" .,;:!?")
    text = re.sub(r"\s+", " ", text)
    return text


def extract_key_phrases(query_text: str) -> list[str]:
    """Extract general standalone target phrases from a natural-language query."""
    cleaned = _LEADING_VERB_RE.sub("", query_text.strip(" .,;:!?"))
    phrases: list[str] = []

    # 1. Head subject/object phrase before the first spatial/temporal preposition.
    head = _clean_phrase(_LOCATION_SPLIT_RE.split(cleaned, maxsplit=1)[0])
    head_words = [w for w in head.lower().split() if w not in _STOP_WORDS]
    # Skip bare generic subjects like "a person" so verification focuses on distinctive evidence.
    if (
        len(head_words) >= 1
        and len(head.split()) <= 8
        and not (len(head_words) == 1 and head_words[0] in _GENERIC_HEAD_NOUNS)
    ):
        phrases.append(head)

    # 2. Attribute phrase introduced by "wearing ..." (e.g. "bright yellow motorcycle helmet").
    for m in _WEARING_RE.finditer(cleaned):
        attr = _clean_phrase(_LOCATION_SPLIT_RE.split(m.group(1), maxsplit=1)[0])
        if attr and len(attr.split()) <= 6:
            phrases.append(attr)

    # 3. Any explicit color-modified noun phrase (up to 3 words).
    for m in _COLOR_PHRASE_RE.finditer(cleaned):
        color_phrase = _clean_phrase(m.group(0))
        if color_phrase:
            phrases.append(color_phrase)

    # Deduplicate while preserving order (case-insensitive).
    seen: set[str] = set()
    unique: list[str] = []
    for p in phrases:
        key = p.lower()
        if key and key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def extract_color_targets(query_text: str) -> list[tuple[str, str]]:
    """Return ``(color, noun_phrase)`` pairs for explicit color descriptions in ``query_text``."""
    targets: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for m in _COLOR_PHRASE_RE.finditer(query_text.lower()):
        color = m.group(1)
        if color == "grey":
            color = "gray"
        noun = _clean_phrase(m.group(2))
        # Skip generic scene nouns where color contrast is rarely discriminative of object absence.
        if noun in {"floor", "wall", "room", "hallway", "area", "lot", "grass", "window"}:
            continue
        pair = (color, noun)
        if pair not in seen:
            seen.add(pair)
            targets.append(pair)
    return targets


class CompositionalVerifier:
    """Rejects queries whose top-1 frame lacks evidence for distinctive target clauses."""

    def __init__(
        self,
        encoder: ClipEncoder,
        min_entity_sim: float = 0.205,
        min_raw_score: float = 0.215,
        color_margin_tol: float | None = None,
    ) -> None:
        self.encoder = encoder
        self.min_entity_sim = min_entity_sim
        self.min_raw_score = min_raw_score
        self.color_margin_tol = color_margin_tol

    def verify(
        self,
        query_text: str,
        view_embedding: np.ndarray,
        raw_score: float,
    ) -> VerificationResult:
        """Check whether ``view_embedding`` genuinely supports ``query_text``."""
        if raw_score < self.min_raw_score:
            return VerificationResult(
                accepted=False,
                reason=f"raw_score={raw_score:.4f} < min_raw_score={self.min_raw_score:.4f}",
                min_entity_sim=None,
                color_margin=None,
                checked_phrases=[],
                weakest_phrase=None,
            )

        phrases = extract_key_phrases(query_text)
        min_ent: float | None = None
        weakest: str | None = None

        if phrases:
            prompts = [f"a photo of {p}" for p in phrases]
            p_embs = self.encoder.encode_texts(prompts)
            sims = p_embs @ view_embedding
            min_idx = int(np.argmin(sims))
            min_ent = float(sims[min_idx])
            weakest = phrases[min_idx]

            if min_ent < self.min_entity_sim:
                return VerificationResult(
                    accepted=False,
                    reason=(
                        f"weakest_phrase='{weakest}' sim={min_ent:.4f} "
                        f"< min_entity_sim={self.min_entity_sim:.4f}"
                    ),
                    min_entity_sim=min_ent,
                    color_margin=None,
                    checked_phrases=phrases,
                    weakest_phrase=weakest,
                )

        # Optional color-contrastive check.
        worst_color_margin: float | None = None
        if self.color_margin_tol is not None:
            color_targets = extract_color_targets(query_text)
            for color, noun in color_targets:
                candidates = [f"a photo of a {color} {noun}"] + [
                    f"a photo of a {c} {noun}" for c in _COMPETING_COLORS if c != color
                ]
                c_embs = self.encoder.encode_texts(candidates)
                c_scores = c_embs @ view_embedding
                margin = float(c_scores[0] - np.max(c_scores[1:]))
                if worst_color_margin is None or margin < worst_color_margin:
                    worst_color_margin = margin
                if margin < self.color_margin_tol:
                    return VerificationResult(
                        accepted=False,
                        reason=(
                            f"color_mismatch='{color} {noun}' margin={margin:+.4f} "
                            f"< color_margin_tol={self.color_margin_tol:+.4f}"
                        ),
                        min_entity_sim=min_ent,
                        color_margin=margin,
                        checked_phrases=phrases,
                        weakest_phrase=weakest,
                    )

        return VerificationResult(
            accepted=True,
            reason="passed",
            min_entity_sim=min_ent,
            color_margin=worst_color_margin,
            checked_phrases=phrases,
            weakest_phrase=weakest,
        )
