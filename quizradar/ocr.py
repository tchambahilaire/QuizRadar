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

_MCQ_MARKER_RE = re.compile(r"(?:^|[\s\(])([A-E1-5])[)\].:\-]\s+", re.IGNORECASE)
_MCQ_SPLIT_RE = re.compile(r"(?=(?:^|[\s\(])[A-E1-5][)\].:\-]\s+)", re.IGNORECASE)
_TF_RE = re.compile(r"\b(vrai|faux|true|false)\b", re.IGNORECASE)


def normalize_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def postprocess_text(text: str) -> str:
    """Corrections légères post-OCR (conservatrices)."""
    t = normalize_text(text)
    if not t:
        return t
    t = t.replace("’", "'").replace("`", "'")
    t = re.sub(r"\s+([?.!,;:])", r"\1", t)
    t = re.sub(r"\(\s+", "(", t)
    t = re.sub(r"\s+\)", ")", t)
    # confusion OCR fréquente: O/0 dans options numériques isolées (prudente)
    t = re.sub(r"\b([A-E])\s*[|]\s*", r"\1) ", t)
    return t.strip()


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
    if len(markers) >= 2 or (len(markers) >= 1 and "?" in upper):
        return True
    # vrai/faux
    tfs = _TF_RE.findall(upper)
    return len(set(m.lower() for m in tfs)) >= 2


def _normalize_option_key(key: str) -> str:
    k = key.upper().strip()
    mapping = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
    return mapping.get(k, k)


def parse_mcq(text: str) -> dict[str, Any] | None:
    """Tente de découper un bloc OCR brut en question + options."""
    clean = normalize_text(text)
    if not clean:
        return None

    # Cas Vrai/Faux
    tf_matches = _TF_RE.findall(clean)
    if len(tf_matches) >= 2 and len(_MCQ_MARKER_RE.findall(clean)) < 2:
        # extrait la question avant le premier vrai/faux
        m = _TF_RE.search(clean)
        q = clean[:m.start()].strip(" :-") if m else clean
        options = []
        seen = set()
        for tok in tf_matches:
            key = "A" if tok.lower() in ("vrai", "true") else "B"
            label = "Vrai" if key == "A" else "Faux"
            if key in seen:
                continue
            seen.add(key)
            options.append({"key": key, "text": label})
        if len(options) >= 2:
            return {"question": q or clean, "options": options, "raw": clean}

    markers = _MCQ_MARKER_RE.findall(clean)
    if len(markers) < 2:
        return None

    parts = [p.strip(" -|") for p in _MCQ_SPLIT_RE.split(clean) if p.strip(" -|")]
    if len(parts) < 3:
        return None

    question = parts[0]
    options: list[dict[str, str]] = []
    seen_keys: set[str] = set()
    for part in parts[1:]:
        m = re.match(r"^[\(\s]*([A-E1-5])[)\].:\-]\s*(.+)$", part, re.IGNORECASE)
        if not m:
            continue
        key = _normalize_option_key(m.group(1))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        options.append({"key": key, "text": normalize_text(m.group(2))})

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


def extract_words_with_confidence(
    data: dict[str, list[Any]], min_conf: int
) -> tuple[str, list[tuple[int, int, int, int]], float]:
    """Comme extract_words, mais retourne aussi la confiance moyenne (0-100)."""
    words: list[str] = []
    boxes: list[tuple[int, int, int, int]] = []
    confs_kept: list[float] = []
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
        if conf_val >= 0:
            confs_kept.append(conf_val)
        try:
            x, y, w, h = int(data["left"][i]), int(data["top"][i]), int(data["width"][i]), int(data["height"][i])
            boxes.append((x, y, w, h))
        except Exception:
            pass
    avg = (sum(confs_kept) / len(confs_kept)) if confs_kept else 0.0
    return normalize_text(" ".join(words)), boxes, round(avg, 1)


def rotate_image(image: Any, rotate: int):
    """Rotation simple (0,90,180,270 degrés)."""
    import cv2  # type: ignore

    r = int(rotate) % 360
    if r == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if r == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if r == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image


def preprocess_image(image: Any, mode: str = "basic"):
    """Prétraite une image BGR pour l'OCR.
    mode: basic | adaptive | none
    Retourne une image (ndarray) en niveaux de gris prête pour Tesseract.
    """
    import cv2  # type: ignore

    if mode == "none":
        if len(getattr(image, "shape", [])) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    # léger upscale si petite image (améliore l'OCR)
    h, w = gray.shape[:2]
    if max(h, w) < 900:
        scale = 900 / max(h, w)
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    if mode == "adaptive":
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11)
    # basic (otsu)
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def ocr_best_effort(image: Any, pytesseract: Any, lang: str, min_conf: int, preprocess: str = "basic", auto_retry: bool = True):
    """Essaie plusieurs prétraitements et garde le meilleur résultat (texte le plus informatif / conf)."""
    modes = [preprocess]
    if auto_retry:
        for m in ["adaptive", "basic", "none"]:
            if m not in modes:
                modes.append(m)
    best = {"text": "", "boxes": [], "conf": 0.0, "mode": preprocess}
    for mode in modes:
        gray = preprocess_image(image, mode=mode)
        data = pytesseract.image_to_data(gray, lang=lang, output_type=pytesseract.Output.DICT)
        text, boxes, conf = extract_words_with_confidence(data, min_conf)
        text = postprocess_text(text)
        score = (len(text), conf)
        best_score = (len(best["text"]), best["conf"])
        if score > best_score:
            best = {"text": text, "boxes": boxes, "conf": conf, "mode": mode}
        # arrêt tôt si bon résultat
        if len(text) >= 20 and conf >= 70:
            break
    return best["text"], best["boxes"], best["conf"], best["mode"]
