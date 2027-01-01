from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Config
from .llm import NoopBackend, build_backend
from .ocr import extract_words, extract_words_with_confidence, is_mcq, is_question, normalize_text, parse_mcq, postprocess_text, preprocess_image, rotate_image, ocr_best_effort


@dataclass
class Stats:
    frames: int = 0
    ocr_frames: int = 0
    questions_detected: int = 0
    answers: int = 0
    cache_hits: int = 0
    errors: int = 0
    total_latency_ms: int = 0
    started_at: float = field(default_factory=time.time)

    def summary(self) -> str:
        elapsed = max(0.0, time.time() - self.started_at)
        avg = (self.total_latency_ms / self.answers) if self.answers else 0.0
        return (
            f"images={self.frames} images_ocr={self.ocr_frames} "
            f"questions={self.questions_detected} réponses={self.answers} "
            f"cache={self.cache_hits} erreurs={self.errors} latence_moy_ms={avg:.0f} durée={elapsed:.1f}s"
        )


def _save_record_jsonl(path: str, record: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _ensure_db(path: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(p) as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS qa_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT,
                session TEXT,
                source TEXT,
                backend TEXT,
                model TEXT,
                mode TEXT,
                question TEXT,
                answer TEXT,
                cached INTEGER,
                latency_ms INTEGER,
                parsed_mcq TEXT
            )
            """
        )
        # migration douce: ajouter colonnes si absentes
        cols = {row[1] for row in con.execute("PRAGMA table_info(qa_history)")}
        if "confidence" not in cols:
            con.execute("ALTER TABLE qa_history ADD COLUMN confidence REAL")
        if "kind" not in cols:
            con.execute("ALTER TABLE qa_history ADD COLUMN kind TEXT")
        con.commit()


def _save_record_db(path: str, record: dict[str, Any]) -> None:
    _ensure_db(path)
    with sqlite3.connect(path) as con:
        con.execute(
            """
            INSERT INTO qa_history (ts, session, source, backend, model, mode, question, answer, cached, latency_ms, parsed_mcq, confidence, kind)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.get("ts"),
                record.get("session"),
                record.get("source"),
                record.get("backend"),
                record.get("model"),
                record.get("mode"),
                record.get("question"),
                record.get("answer"),
                1 if record.get("cached") else 0,
                int(record.get("latency_ms") or 0),
                json.dumps(record.get("parsed_mcq"), ensure_ascii=False) if record.get("parsed_mcq") else None,
                float(record.get("confidence") or 0.0),
                record.get("kind"),
            ),
        )
        con.commit()


def _cache_key(text: str) -> str:
    normalized = normalize_text(text).lower()
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()


def _load_cache(path: str) -> dict[str, str]:
    p = Path(path)
    if not path or not p.exists():
        return {}
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _save_cache(path: str, cache: dict[str, str]) -> None:
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def _parse_screen_source(source: str) -> int | None:
    s = str(source).strip().lower()
    if s == "screen":
        return 1
    if s.startswith("screen:"):
        part = s.split(":", 1)[1].strip() or "1"
        if not part.isdigit():
            raise RuntimeError("Source d'écran invalide. Utilise 'screen' ou 'screen:<index>'.")
        return int(part)
    return None


def _ocr_image(image: Any, config: Config, pytesseract: Any):
    image = rotate_image(image, getattr(config, "rotate", 0))
    try:
        text, boxes, conf, used_mode = ocr_best_effort(
            image, pytesseract, config.lang, config.min_conf,
            preprocess=config.preprocess, auto_retry=getattr(config, "auto_retry_ocr", True),
        )
    except pytesseract.TesseractNotFoundError as exc:
        raise RuntimeError("Tesseract OCR introuvable. Installe-le et vérifie que `tesseract` est dans le PATH.") from exc
    return text, boxes, conf, used_mode


def _ask_with_cache(backend: Any, text: str, cache: dict[str, str], stats: Stats) -> tuple[str, bool, int]:
    ck = _cache_key(text)
    if ck in cache:
        stats.cache_hits += 1
        return cache[ck], True, 0
    t0 = time.time()
    answer = backend.ask(text)
    latency_ms = int((time.time() - t0) * 1000)
    cache[ck] = answer
    stats.answers += 1
    stats.total_latency_ms += latency_ms
    return answer, False, latency_ms


def _persist_record(config: Config, record: dict[str, Any]) -> None:
    if config.save_path:
        _save_record_jsonl(config.save_path, record)
    if config.db_path:
        _save_record_db(config.db_path, record)


def _speak(text: str) -> None:
    # best-effort, aucun crash si indisponible
    import shutil, subprocess, sys
    if not text:
        return
    cmd = None
    if shutil.which("spd-say"):
        cmd = ["spd-say", text[:400]]
    elif sys.platform == "darwin" and shutil.which("say"):
        cmd = ["say", text[:400]]
    elif shutil.which("espeak"):
        cmd = ["espeak", text[:400]]
    if cmd:
        try:
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass


def _analyze_single_image(image: Any, config: Config, session: str, backend: Any, stats: Stats, cache: dict[str, str], source_label: str, cv2: Any, pytesseract: Any) -> dict[str, Any] | None:
    stats.frames += 1
    stats.ocr_frames += 1
    text, _boxes, conf, used_mode = _ocr_image(image, config, pytesseract)
    if not text:
        print(f"[{source_label}] Aucun texte détecté. (confiance={conf})")
        return None
    parsed = parse_mcq(text)
    kind = "qcm" if parsed else ("question" if is_question(text) else "texte")
    stats.questions_detected += 1 if kind in ("qcm", "question") else 0
    print(f"\n[{source_label}] Texte détecté ({kind}, confiance={conf}, preprocess={used_mode}):\n{text}")
    if parsed:
        print("Options:")
        for opt in parsed.get("options", []):
            print(f"  {opt['key']}. {opt['text']}")
    try:
        answer, cached, latency_ms = _ask_with_cache(backend, text, cache, stats)
    except Exception as exc:
        stats.errors += 1
        raise RuntimeError(f"Erreur LLM : {exc}") from exc
    label = "RÉPONSE (cache)" if cached else "RÉPONSE"
    print(f"\n{label}:\n{answer}")
    if getattr(config, "speak", False):
        _speak(answer)
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "session": session,
        "source": source_label,
        "backend": backend.name,
        "model": config.model,
        "mode": config.mode,
        "question": text,
        "answer": answer,
        "cached": cached,
        "latency_ms": latency_ms,
        "parsed_mcq": parsed,
        "kind": kind,
        "confidence": conf,
        "preprocess_used": used_mode,
    }
    _persist_record(config, record)
    _save_cache(config.cache_path, cache)
    return record


def _load_image_from_clipboard(cv2: Any):
    # Best-effort: try PIL ImageGrab (common on desktops). No hard dependency.
    try:
        from PIL import ImageGrab  # type: ignore
        import numpy as np  # type: ignore
    except Exception as exc:
        raise RuntimeError("Mode presse-papiers indisponible (installe pillow: pip install pillow).") from exc
    img = ImageGrab.grabclipboard()
    if img is None:
        raise RuntimeError("Presse-papiers vide ou ne contient pas d'image.")
    if not hasattr(img, "save"):
        # parfois une liste de chemins
        if isinstance(img, list) and img:
            return cv2.imread(str(img[0]))
        raise RuntimeError("Le presse-papiers ne contient pas une image utilisable.")
    import numpy as np  # type: ignore
    arr = np.array(img.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _run_image_mode(config: Config, session: str, cv2: Any, pytesseract: Any) -> Stats:
    backend = NoopBackend(config) if config.dry_run else build_backend(config)
    stats = Stats()
    cache = _load_cache(config.cache_path)

    # collecte des images à traiter
    sources: list[tuple[str, Any]] = []
    if config.clipboard:
        image = _load_image_from_clipboard(cv2)
        sources.append(("clipboard", image))
    elif config.batch_dir:
        d = Path(config.batch_dir)
        if not d.is_dir():
            raise RuntimeError(f"Dossier batch introuvable: {config.batch_dir}")
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
        files = sorted([p for p in d.iterdir() if p.suffix.lower() in exts])
        if not files:
            raise RuntimeError(f"Aucune image trouvée dans: {config.batch_dir}")
        for p in files:
            img = cv2.imread(str(p))
            if img is None:
                print(f"[batch] Image illisible, ignorée: {p}")
                stats.errors += 1
                continue
            sources.append((str(p), img))
    else:
        image = cv2.imread(config.image_path)
        if image is None:
            raise RuntimeError(f"Impossible de lire l'image: {config.image_path}")
        sources.append((config.image_path, image))

    print(f"Session : {session}")
    print(f"Moteur : {backend.name} ({config.model}) mode={config.mode} langue_réponse={config.answer_lang}")
    print(f"OCR    : moteur={config.ocr_engine} langue={config.lang} confiance_min={config.min_conf} preprocess={config.preprocess}")
    if config.cache_path:
        print(f"Cache  : {config.cache_path} ({len(cache)} entrées)")

    for label, image in sources:
        try:
            _analyze_single_image(image, config, session, backend, stats, cache, label, cv2, pytesseract)
        except Exception as exc:
            stats.errors += 1
            print(f"Erreur sur {label}: {exc}")

    print("\n" + stats.summary())
    return stats


def run(config: Config) -> Stats:
    try:
        import cv2  # type: ignore
        import pytesseract  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "Dépendances manquantes. Installe-les avec : pip install -r requirements.txt"
        ) from exc

    screen_index = _parse_screen_source(config.source)
    session = config.session or datetime.now().strftime("session-%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]

    # Mode image unique / batch / clipboard
    if config.image_path or config.batch_dir or config.clipboard:
        return _run_image_mode(config, session, cv2, pytesseract)

    def open_capture(source: str):
        if str(source).isdigit():
            return cv2.VideoCapture(int(source))
        return cv2.VideoCapture(source)

    def grab_screen_frame(monitor_index: int):
        try:
            import mss  # type: ignore
            import numpy as np  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "La capture d'écran nécessite les paquets 'mss' et 'numpy'. Installe-les avec : pip install mss numpy"
            ) from exc
        with mss.mss() as sct:
            monitors = sct.monitors  # [tout, écran1, écran2, ...]
            if monitor_index < 0 or monitor_index >= len(monitors):
                raise RuntimeError(f"Index d'écran invalide : {monitor_index}. Écrans détectés : 0..{len(monitors)-1}")
            shot = sct.grab(monitors[monitor_index])
            frame = np.array(shot)
            # BGRA -> BGR
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    def draw_label(frame: Any, lines: list[str]) -> None:
        if not lines:
            return
        x, y = 10, 20
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        thickness = 1
        padding = 8
        line_h = 20
        max_w = 0
        for line in lines[:8]:
            (w, _), _ = cv2.getTextSize(line, font, scale, thickness)
            max_w = max(max_w, w)
        h = padding * 2 + line_h * min(len(lines), 8)
        w_box = padding * 2 + max_w
        overlay = frame.copy()
        cv2.rectangle(overlay, (x - 4, y - 16), (x + w_box, y - 16 + h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
        for i, line in enumerate(lines[:8]):
            yy = y + i * line_h
            cv2.putText(frame, line, (x + padding - 4, yy), font, scale, (240, 240, 240), thickness, cv2.LINE_AA)

    def apply_roi(frame: Any, roi: tuple[int, int, int, int] | None):
        if not roi:
            return frame, (0, 0)
        x, y, w, h = roi
        H, W = frame.shape[:2]
        x = max(0, min(x, W - 1))
        y = max(0, min(y, H - 1))
        w = max(1, min(w, W - x))
        h = max(1, min(h, H - y))
        return frame[y : y + h, x : x + w], (x, y)

    backend = NoopBackend(config) if config.dry_run else build_backend(config)
    cap = None
    if screen_index is None:
        cap = open_capture(config.source)
        if not cap.isOpened():
            raise RuntimeError(f"Impossible d'ouvrir la source vidéo : {config.source}")

    print(f"Source : {config.source}")
    print(f"Session : {session}")
    print(f"Moteur : {backend.name} ({config.model}) mode={config.mode} langue_réponse={config.answer_lang}")
    print(f"OCR    : moteur={config.ocr_engine} langue={config.lang} confiance_min={config.min_conf} saut_images={config.frame_skip} preprocess={config.preprocess}")
    if config.save_path:
        print(f"Journal : {config.save_path}")
    if config.db_path:
        print(f"Base   : {config.db_path}")
    if config.cache_path:
        print(f"Cache  : {config.cache_path}")
    print("Appuie sur 'q' pour quitter.")

    stats = Stats()
    cache: dict[str, str] = _load_cache(config.cache_path)
    last_key = ""
    last_seen_at = 0.0
    last_question = ""
    last_answer = ""
    status = "Prêt"
    roi = config.roi

    try:
        # Sélection de la zone (ROI) sur la première image
        if config.select_roi:
            if screen_index is None:
                ret, first = cap.read()  # type: ignore[union-attr]
                if not ret or first is None:
                    raise RuntimeError("Impossible de lire une image pour sélectionner la zone (ROI).")
            else:
                first = grab_screen_frame(screen_index)
            first = cv2.resize(first, (960, 540))
            r = cv2.selectROI("Sélectionne la zone de question (Entrée pour valider)", first, showCrosshair=True)
            cv2.destroyWindow("Sélectionne la zone de question (Entrée pour valider)")
            if r and r[2] > 0 and r[3] > 0:
                roi = (int(r[0]), int(r[1]), int(r[2]), int(r[3]))
                print(f"Zone sélectionnée : {roi[0]},{roi[1]},{roi[2]},{roi[3]}")

        while True:
            if screen_index is None:
                ret, frame = cap.read()  # type: ignore[union-attr]
                if not ret or frame is None:
                    print("Flux vidéo terminé ou image illisible.")
                    break
            else:
                try:
                    frame = grab_screen_frame(screen_index)
                except Exception as exc:
                    stats.errors += 1
                    print(f"Erreur de capture d'écran : {exc}")
                    time.sleep(1)
                    continue

            stats.frames += 1
            frame = cv2.resize(frame, (960, 540))
            display = frame.copy()

            if roi:
                cv2.rectangle(display, (roi[0], roi[1]), (roi[0] + roi[2], roi[1] + roi[3]), (255, 180, 0), 2)

            if stats.frames % config.frame_skip == 0:
                stats.ocr_frames += 1
                ocr_frame, offset = apply_roi(frame, roi)
                ocr_frame = rotate_image(ocr_frame, getattr(config, "rotate", 0))
                try:
                    text, boxes, conf, used_mode = ocr_best_effort(
                        ocr_frame, pytesseract, config.lang, config.min_conf,
                        preprocess=config.preprocess, auto_retry=getattr(config, "auto_retry_ocr", True),
                    )
                except pytesseract.TesseractNotFoundError as exc:
                    raise RuntimeError(
                        "Tesseract OCR introuvable. Installe-le et vérifie que `tesseract` est dans le PATH."
                    ) from exc
                except pytesseract.TesseractError as exc:
                    stats.errors += 1
                    status = f"Erreur OCR : {exc}"
                    print(status)
                    text, boxes, conf, used_mode = "", [], 0.0, config.preprocess

                if True:
                    # text/boxes/conf déjà calculés (best-effort)
                    for (x, y, w, h) in boxes:
                        cv2.rectangle(display, (x + offset[0], y + offset[1]), (x + offset[0] + w, y + offset[1] + h), (0, 200, 0), 1)

                    if text and (is_question(text) or is_mcq(text)):
                        key = normalize_text(text).lower()
                        now = time.time()
                        if key and (key != last_key or (now - last_seen_at) >= config.cooldown):
                            last_key = key
                            last_seen_at = now
                            last_question = text
                            stats.questions_detected += 1
                            parsed = parse_mcq(text)
                            status = f"Question détectée (conf={conf})"
                            print(f"\nQUESTION : {text}")
                            if parsed:
                                opts = " ".join(f"[{o['key']}] {o['text']}" for o in parsed["options"])
                                print(f"OPTIONS  : {opts}")

                            try:
                                answer, cached, latency_ms = _ask_with_cache(backend, text, cache, stats)
                            except Exception as exc:
                                stats.errors += 1
                                status = f"Erreur LLM : {exc}"
                                print(status)
                                answer = ""
                                cached = False
                                latency_ms = 0

                            if answer:
                                status = "Réponse (cache)" if cached else "Réponse prête"
                                label = "RÉPONSE (cache)" if cached else "RÉPONSE"
                                print(f"{label} : {answer}")
                                if getattr(config, "speak", False):
                                    _speak(answer)
                                last_answer = answer
                                record = {
                                    "ts": datetime.now(timezone.utc).isoformat(),
                                    "session": session,
                                    "question": text,
                                    "parsed_mcq": parsed,
                                    "answer": answer,
                                    "backend": backend.name,
                                    "model": config.model,
                                    "source": config.source,
                                    "mode": config.mode,
                                    "cached": cached,
                                    "latency_ms": latency_ms,
                                    "kind": "qcm" if parsed else "question",
                                    "confidence": conf,
                                    "preprocess_used": used_mode,
                                }
                                _persist_record(config, record)
                                _save_cache(config.cache_path, cache)
                                if config.once:
                                    draw_label(display, [f"QuizRadar | {status}", f"Q : {last_question[:90]}", f"R : {last_answer[:90]}"])
                                    cv2.imshow("QuizRadar (q pour quitter)", display)
                                    cv2.waitKey(500)
                                    print(f"\nStatistiques : {stats.summary()}")
                                    return stats
                    elif text:
                        status = f"Texte détecté (pas une question, conf={conf})"

            panel = [
                f"QuizRadar | {status}",
                f"Stats : q={stats.questions_detected} r={stats.answers} cache={stats.cache_hits} err={stats.errors}",
            ]
            if roi:
                panel.append(f"Zone : {roi[0]},{roi[1]},{roi[2]},{roi[3]}")
            if last_question:
                q = last_question if len(last_question) <= 95 else last_question[:92] + "..."
                panel.append(f"Q : {q}")
            if last_answer:
                a = last_answer.replace("\n", " ")
                a = a if len(a) <= 95 else a[:92] + "..."
                panel.append(f"R : {a}")
            draw_label(display, panel)

            cv2.imshow("QuizRadar (q pour quitter)", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        print("\nArrêt demandé par l'utilisateur.")
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        _save_cache(config.cache_path, cache)
        print(f"Statistiques : {stats.summary()}")
    return stats
