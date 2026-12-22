"""Pause-annotation-driven chunker (Fish Audio Story-Studio pattern).

Fish s2-pro renders at most about 1s of silence however the text asks for it
(fishaudio/fish-speech#896), so pause-shaped tags (`[long pause]`,
`[N second pause]`, `[pause for two seconds]`, ...) are structural: the text is
split at each one, and each Chunk carries a `silence_after` that the stitcher
fills with silent MP3. Other tags (`[emphasis]`, `[thoughtfully]`, ...) stay
inline for Fish to render.

Within a segment, whole sentences are packed into chunks with `silence_after=0`
between them. A chunk closes before a sentence that would take it past
TARGET_CHARS, or at a paragraph break once it holds SOFT_CLOSE_CHARS. A sentence is
never split, so one longer than TARGET_CHARS becomes an oversized chunk.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

TARGET_CHARS = 2000
SOFT_CLOSE_CHARS = 1200

# Any bracket body containing the word "pause".
_PAUSE_TAG_RE = re.compile(r"\[(?P<body>[^\[\]\n]*\bpause\b[^\[\]\n]*)\]")


def parse_pause_duration(body: str) -> float:
    """Map a pause-tag body to a silence duration in seconds. An explicit number
    of seconds wins; then "very long", "long" and "short"; else a bare pause."""
    low = body.lower().strip()
    # Digit form: "3 second pause", "pause for 2 seconds"
    m = re.search(r"(\d+(?:\.\d+)?)\s*second", low)
    if m:
        return float(m.group(1))
    # Word-number form: only the common cases the upstream model emits.
    word_to_n = {"one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0, "five": 5.0}
    m = re.search(r"\b(one|two|three|four|five)\b.*\bsecond", low)
    if m:
        return word_to_n[m.group(1)]
    if "very long" in low:
        return 1.5
    if "long" in low:
        return 1.0
    if "short" in low:
        return 0.3
    return 0.5  # bare [pause] or unrecognized variant


@dataclass(frozen=True)
class Chunk:
    text: str            # text sent to Fish (no pause tags)
    index: int
    silence_after: float = 0.0  # seconds of silent MP3 to append after this chunk


def normalize(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in text.split("\n\n") if p.strip()]


_NLP: Any | None = None


def _get_nlp() -> Any:
    global _NLP
    if _NLP is None:
        import spacy

        _NLP = spacy.load(
            "en_core_web_sm",
            exclude=["ner", "lemmatizer", "attribute_ruler", "tagger"],
        )
    return _NLP


def segment_paragraph(paragraph: str, *, nlp: Any | None = None) -> list[str]:
    nlp = nlp or _get_nlp()
    return [s.text.strip() for s in nlp(paragraph).sents if s.text.strip()]


# Greedy sentence-packing of one segment without pause tags. A sentence is never
# split, so one longer than `target` becomes a chunk of its own.
def _pack_segment(
    text: str,
    *,
    target: int,
    soft: int,
    nlp: Any | None,
) -> list[str]:
    if not text.strip():
        return []
    paragraphs = split_paragraphs(text)
    if not paragraphs:
        return []
    sentences: list[tuple[str, int]] = []
    for p_idx, para in enumerate(paragraphs):
        for sent in segment_paragraph(para, nlp=nlp):
            sentences.append((sent, p_idx))
    if not sentences:
        return []

    def render(items: list[tuple[str, int]]) -> str:
        parts: list[str] = []
        last_p: int | None = None
        for sentence, p_idx in items:
            if last_p is None:
                parts.append(sentence)
            elif p_idx != last_p:
                parts.append("\n\n")
                parts.append(sentence)
            else:
                parts.append(" ")
                parts.append(sentence)
            last_p = p_idx
        return "".join(parts)

    out: list[str] = []
    buf: list[tuple[str, int]] = []
    for sentence, p_idx in sentences:
        if buf and buf[-1][1] != p_idx and len(render(buf)) >= soft:
            out.append(render(buf))
            buf = []
        if buf and len(render(buf + [(sentence, p_idx)])) > target:
            out.append(render(buf))
            buf = []
        buf.append((sentence, p_idx))
    if buf:
        out.append(render(buf))
    return out


def chunk_text(
    text: str,
    *,
    nlp: Any | None = None,
    target: int = TARGET_CHARS,
    soft: int = SOFT_CLOSE_CHARS,
) -> list[Chunk]:
    """Split text at pause-shaped tags and sentence-pack each segment into Chunks."""
    text = normalize(text)
    if not text:
        return []

    matches = list(_PAUSE_TAG_RE.finditer(text))
    if not matches:
        sub_chunks = _pack_segment(text, target=target, soft=soft, nlp=nlp)
        return [
            Chunk(text=t, index=i, silence_after=0.0)
            for i, t in enumerate(sub_chunks)
        ]

    chunks: list[Chunk] = []
    cursor = 0
    for m in matches:
        segment = text[cursor:m.start()]
        cursor = m.end()
        sub_chunks = _pack_segment(segment, target=target, soft=soft, nlp=nlp)
        if not sub_chunks:
            # Empty segment (adjacent tags, or a tag at the start): there is no
            # text to send, so the pause goes onto the previous chunk, or is
            # dropped at the very start.
            if chunks:
                prev = chunks[-1]
                chunks[-1] = Chunk(
                    text=prev.text,
                    index=prev.index,
                    silence_after=prev.silence_after + parse_pause_duration(m.group("body")),
                )
            continue
        for i, t in enumerate(sub_chunks):
            silence = (
                parse_pause_duration(m.group("body"))
                if i == len(sub_chunks) - 1
                else 0.0
            )
            chunks.append(
                Chunk(text=t, index=len(chunks), silence_after=silence)
            )

    tail = text[cursor:]
    sub_chunks = _pack_segment(tail, target=target, soft=soft, nlp=nlp)
    for t in sub_chunks:
        chunks.append(Chunk(text=t, index=len(chunks), silence_after=0.0))

    return chunks
