from __future__ import annotations

import re
from typing import Any

QUESTION_PREFIXES = (
    "what", "how", "why", "when", "where", "who", "which", "whose",
    "is", "are", "can", "could", "do", "does", "did", "will", "would", "should",
    "name", "select", "choose",
    "quel", "quelle", "quels", "quelles", "quand", "comment", "pourquoi",
    "qui", "est-ce", "combien", "lequel", "laquelle", "où", "parmi",
)

_MCQ_MARKER_RE = re.compile(r"(?:^|[\s\(])([A-E])[)\].:\-]\s+", re.IGNORECASE)
_MCQ_SPLIT_RE = re.compile(r"(?=(?:^|[\s\(])[A-E][)\].:\-]\s+)", re.IGNORECASE)


def normalize_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def is_question(text: str) -> bool:
    """Heuristique : détecte si le texte OCR ressemble à une question."""
    text = normalize_text(text).lower().strip(" \"'`")
    if len(text) < 6:
        return False
    if "?" in text:
        return True
    if text.startswith(QUESTION_PREFIXES):
        return True
    return False


def is_mcq(text: str) -> bool:
    """Heuristique : détecte les marqueurs d'options de QCM (A), A., A: ...)."""
    upper = normalize_text(text).upper()
    if len(upper) < 6:
        return False
    markers = _MCQ_MARKER_RE.findall(upper)
    return len(markers) >= 2 or (len(markers) >= 1 and "?" in upper)


def parse_mcq(text: str) -> dict[str, Any] | None:
    """Tente de découper un bloc OCR brut en question + options."""
    clean = normalize_text(text)
    if not clean:
        return None
    markers = _MCQ_MARKER_RE.findall(clean)
    if len(markers) < 2:
        return None

    parts = [p.strip(" -|") for p in _MCQ_SPLIT_RE.split(clean) if p.strip(" -|")]
    if len(parts) < 3:
        return None

    question = parts[0]
    options: list[dict[str, str]] = []
    for part in parts[1:]:
        m = re.match(r"^[\(\s]*([A-E])[)\].:\-]\s*(.+)$", part, re.IGNORECASE)
        if not m:
            continue
        options.append({"key": m.group(1).upper(), "text": normalize_text(m.group(2))})

    if len(options) < 2:
        return None
    if not question:
        question = clean
    return {"question": question, "options": options, "raw": clean}


def extract_words(data: dict[str, list[Any]], min_conf: int) -> tuple[str, list[tuple[int, int, int, int]]]:
    """Retourne (texte_assemblé, boîtes) depuis la sortie de pytesseract.image_to_data."""
    words: list[str] = []
    boxes: list[tuple[int, int, int, int]] = []
    texts = data.get("text", [])
    confs = data.get("conf", [])
    for i, raw in enumerate(texts):
        text = normalize_text(raw)
        if not text:
            continue
        conf_raw = confs[i] if i < len(confs) else "-1"
        try:
            conf_val = float(conf_raw)
        except (TypeError, ValueError):
            conf_val = -1.0
        if conf_val < min_conf:
            continue
        words.append(text)
        try:
            x, y, w, h = int(data["left"][i]), int(data["top"][i]), int(data["width"][i]), int(data["height"][i])
            boxes.append((x, y, w, h))
        except Exception:
            pass
    return normalize_text(" ".join(words)), boxes
