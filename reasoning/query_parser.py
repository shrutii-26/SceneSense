"""
SceneSense — Query Parser
Classifies natural-language questions into intents and extracts object hints.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, List


# ── Intent definitions ────────────────────────────────────────────────

INTENT_PATTERNS = {
    "count": [
        r"\bhow many\b",
        r"\bcount\b",
        r"\bnumber of\b",
        r"\btotal\b.{0,20}\bobject",
    ],
    "presence": [
        r"\bis there\b",
        r"\bare there\b",
        r"\bdo (you |i )?see\b",
        r"\bcan (you )?see\b",
        r"\bcan (you )?find\b",
        r"\bany\b.{0,30}\b(visible|present|there)\b",
        r"\bsomeone\b",
        r"\banyone\b",
        r"\bis (a|an|the)\b",
    ],
    "list": [
        r"\bwhat (objects|things|items)\b",
        r"\blist\b",
        r"\bwhat('s| is| are)\b.{0,30}(scene|image|photo|visible)",
        r"\bwhat do you see\b",
        r"\bdescribe\b",
        r"\btell me (about|what)\b",
        r"\bshow me\b",
    ],
    "relation": [
        r"\b(on|in|near|next to|beside|on top of|under|above|below)\b",
        r"\bholding\b",
        r"\bcarrying\b",
        r"\bwearing\b",
        r"\bsitting\b",
        r"\bstanding\b",
    ],
    "color": [
        r"\bwhat (color|colour)\b",
        r"\bcolor of\b",
        r"\bcolour of\b",
    ],
    "location": [
        r"\bwhere (is|are)\b",
        r"\bposition of\b",
        r"\blocation of\b",
        r"\bleft|right|top|bottom|center|middle\b",
    ],
}

# Words to strip when extracting the object hint
_STRIP_PHRASES = [
    "how many",
    "is there",
    "are there",
    "do you see",
    "can you see",
    "can you find",
    "what is",
    "what are",
    "where is",
    "where are",
    "the color of",
    "the colour of",
    "a ",
    "an ",
    "the ",
    "in the image",
    "in the photo",
    "in the scene",
    "in the picture",
    "on the table",
    "at the",
]

_STOP_WORDS = {
    "are",
    "is",
    "was",
    "were",
    "be",
    "been",
    "have",
    "has",
    "do",
    "does",
    "did",
    "will",
    "would",
    "could",
    "should",
    "there",
    "here",
    "what",
    "which",
    "who",
    "that",
    "this",
    "it",
    "its",
    "of",
    "on",
    "in",
    "at",
    "to",
    "for",
    "with",
}


# ── Parsed query ──────────────────────────────────────────────────────


@dataclass
class ParsedQuery:
    raw: str
    intent: str
    object_hint: Optional[str] = None
    relation: Optional[str] = None
    modifiers: List[str] = field(default_factory=list)

    def __str__(self):
        return (
            f"ParsedQuery(intent={self.intent!r}, "
            f"object={self.object_hint!r}, "
            f"relation={self.relation!r})"
        )


# ── Parser ────────────────────────────────────────────────────────────


class QueryParser:
    """
    Parses a natural-language question into a ParsedQuery.

    Usage
    -----
    parser = QueryParser()
    pq = parser.parse("How many cars are in the image?")
    print(pq.intent)        # "count"
    print(pq.object_hint)   # "cars"
    """

    def parse(self, question: str) -> ParsedQuery:
        intent = self._classify(question)
        object_hint = self._extract_object(question)
        relation = self._extract_relation(question)
        modifiers = self._extract_modifiers(question)

        return ParsedQuery(
            raw=question,
            intent=intent,
            object_hint=object_hint,
            relation=relation,
            modifiers=modifiers,
        )

    # ── Intent classification ─────────────────────────────────────────

    def _classify(self, question: str) -> str:
        q = question.lower()
        for intent, patterns in INTENT_PATTERNS.items():
            if any(re.search(p, q) for p in patterns):
                return intent
        return "generic"

    # ── Object extraction ─────────────────────────────────────────────

    def _extract_object(self, question: str) -> Optional[str]:
        q = question.lower().rstrip("?.!")
        for phrase in _STRIP_PHRASES:
            q = q.replace(phrase, " ")
        tokens = [t for t in q.split() if t and t not in _STOP_WORDS]
        # Prefer nouns — pick the first meaningful token
        return tokens[0] if tokens else None

    # ── Relation extraction ───────────────────────────────────────────

    def _extract_relation(self, question: str) -> Optional[str]:
        match = re.search(
            r"\b(on|in|near|next to|beside|on top of|under|above|below"
            r"|holding|carrying|wearing|sitting|standing)\b",
            question.lower(),
        )
        return match.group(0) if match else None

    # ── Modifier extraction ───────────────────────────────────────────

    def _extract_modifiers(self, question: str) -> List[str]:
        """Extract colour, size, or quantity modifiers."""
        modifiers = []
        colours = re.findall(
            r"\b(red|blue|green|yellow|black|white|orange|purple|brown|gray|grey)\b",
            question.lower(),
        )
        sizes = re.findall(r"\b(large|small|big|tiny|huge)\b", question.lower())
        modifiers.extend(colours)
        modifiers.extend(sizes)
        return modifiers
