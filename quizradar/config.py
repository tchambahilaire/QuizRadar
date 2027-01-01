from __future__ import annotations

import argparse
import os
from dataclasses import dataclass


@dataclass
class Config:
    source: str
    backend: str  # "gguf", "ollama", "openai"
    model: str
    lang: str
    frame_skip: int
    min_conf: int
    max_tokens: int
    threads: int
    n_ctx: int
    save_path: str
    cooldown: int
    dry_run: bool = False
    once: bool = False
    mode: str = "short"  # short|explain|mcq-only
    answer_lang: str = "auto"  # auto|fr|en
    roi: tuple[int, int, int, int] | None = None
    select_roi: bool = False
    api_base: str = "http://127.0.0.1:1234/v1"
    api_key: str = ""
    session: str = ""
    db_path: str = ""
    image_path: str = ""
    # nouveaux
    prompt_file: str = ""
    cache_path: str = ""
    preprocess: str = "basic"  # basic|adaptive|none
    ocr_engine: str = "tesseract"  # tesseract (fallback easyocr si dispo)
    batch_dir: str = ""
    clipboard: bool = False
    rotate: int = 0  # 0|90|180|270
    auto_retry_ocr: bool = True
    speak: bool = False
    auth_token: str = ""


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _parse_roi(value: str) -> tuple[int, int, int, int] | None:
    value = (value or "").strip()
    if not value:
        return None
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("ROI doit être au format x,y,w,h")
    try:
        x, y, w, h = (int(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("ROI doit contenir 4 entiers: x,y,w,h") from exc
    if w <= 0 or h <= 0 or x < 0 or y < 0:
        raise argparse.ArgumentTypeError("ROI invalide (x,y>=0 et w,h>0)")
    return (x, y, w, h)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="QuizRadar : lit une source vidéo/écran/image, détecte les questions par OCR, puis répond via un LLM local."
    )
    parser.add_argument("--image", default="", help="Chemin d'une image à analyser (mode capture unique, sans vidéo).")
    parser.add_argument("--source", default=_env("QUIZRADAR_SOURCE", "http://127.0.0.1:8080/video"),
                        help="Source : URL de caméra IP, index de webcam (0) ou écran (« screen », « screen:0 »).")
    parser.add_argument("--backend", choices=["gguf", "ollama", "openai"], default=_env("QUIZRADAR_BACKEND", "gguf"),
                        help="Moteur LLM à utiliser.")
    parser.add_argument("--model", default=_env("QUIZRADAR_MODEL", _env("QUIZRADAR_OLLAMA_MODEL", "mistral-7b-instruct-v0.1.Q4_K_M.gguf")),
                        help="Chemin du modèle GGUF, nom Ollama ou nom de modèle d'API compatible OpenAI.")
    parser.add_argument("--lang", default=_env("QUIZRADAR_LANG", "eng"), help="Langue(s) Tesseract (ex. : eng+fra).")
    parser.add_argument("--frame-skip", type=int, default=int(_env("QUIZRADAR_FRAME_SKIP", "30")), help="Lancer l'OCR toutes les N images.")
    parser.add_argument("--min-conf", type=int, default=int(_env("QUIZRADAR_MIN_CONF", "60")), help="Confiance OCR minimale (0-100).")
    parser.add_argument("--max-tokens", type=int, default=int(_env("QUIZRADAR_MAX_TOKENS", "256")), help="Nombre maximal de jetons de réponse.")
    parser.add_argument("--threads", type=int, default=int(_env("QUIZRADAR_THREADS", "4")), help="Threads CPU (GGUF).")
    parser.add_argument("--n-ctx", type=int, default=int(_env("QUIZRADAR_N_CTX", "2048")), help="Taille du contexte (GGUF).")
    parser.add_argument("--save", default=_env("QUIZRADAR_SAVE", ""), help="Fichier JSONL de sortie (optionnel).")
    parser.add_argument("--db", default=_env("QUIZRADAR_DB", ""), help="Fichier SQLite de sortie (optionnel).")
    parser.add_argument("--cooldown", type=int, default=int(_env("QUIZRADAR_COOLDOWN", "8")), help="Délai anti-doublon en secondes.")
    parser.add_argument("--dry-run", action="store_true", help="Détection OCR uniquement, sans appel au LLM.")
    parser.add_argument("--once", action="store_true", help="Quitter après la première réponse.")
    parser.add_argument("--mode", choices=["short", "explain", "mcq-only"], default=_env("QUIZRADAR_MODE", "short"), help="Style de réponse.")
    parser.add_argument("--answer-lang", choices=["auto", "fr", "en"], default=_env("QUIZRADAR_ANSWER_LANG", "auto"), help="Langue de la réponse.")
    parser.add_argument("--roi", type=_parse_roi, default=_parse_roi(_env("QUIZRADAR_ROI", "")), help="Zone OCR x,y,l,h.")
    parser.add_argument("--select-roi", action="store_true", help="Sélectionner la zone OCR à la souris au démarrage.")
    parser.add_argument("--api-base", default=_env("QUIZRADAR_API_BASE", "http://127.0.0.1:1234/v1"), help="URL de base de l'API compatible OpenAI.")
    parser.add_argument("--api-key", default=_env("QUIZRADAR_API_KEY", ""), help="Clé API (si nécessaire).")
    parser.add_argument("--session", default=_env("QUIZRADAR_SESSION", ""), help="Nom de session pour l'historique.")
    # nouveaux
    parser.add_argument("--prompt-file", default=_env("QUIZRADAR_PROMPT_FILE", ""), help="Fichier texte contenant un prompt personnalisé.")
    parser.add_argument("--cache-path", default=_env("QUIZRADAR_CACHE", ""), help="Fichier JSON pour cache persistant des réponses.")
    parser.add_argument("--preprocess", choices=["basic", "adaptive", "none"], default=_env("QUIZRADAR_PREPROCESS", "basic"), help="Prétraitement image pour OCR.")
    parser.add_argument("--ocr-engine", choices=["tesseract", "easyocr"], default=_env("QUIZRADAR_OCR_ENGINE", "tesseract"), help="Moteur OCR (easyocr si installé).")
    parser.add_argument("--batch-dir", default="", help="Dossier d'images à analyser en lot (mode batch).")
    parser.add_argument("--clipboard", action="store_true", help="Lire une image depuis le presse-papiers (nécessite un support OS).")
    parser.add_argument("--rotate", type=int, choices=[0,90,180,270], default=int(_env("QUIZRADAR_ROTATE", "0")), help="Rotation de l'image (degrés).")
    parser.add_argument("--no-auto-retry-ocr", action="store_true", help="Désactiver le retry OCR automatique (multi-prétraitements).")
    parser.add_argument("--speak", action="store_true", help="Lire la réponse à voix haute (best-effort).")
    parser.add_argument("--auth-token", default=_env("QUIZRADAR_AUTH_TOKEN", ""), help="Jeton requis pour l'UI web/API (optionnel).")
    return parser


def from_args(args: argparse.Namespace) -> Config:
    model = args.model
    if args.backend == "ollama" and model.endswith(".gguf"):
        model = _env("QUIZRADAR_OLLAMA_MODEL", "tinyllama")
    if args.backend == "openai" and model.endswith(".gguf"):
        model = _env("QUIZRADAR_OPENAI_MODEL", "local-model")

    return Config(
        source=str(args.source),
        backend=args.backend,
        model=model,
        lang=args.lang,
        frame_skip=max(1, int(args.frame_skip)),
        min_conf=max(0, min(100, int(args.min_conf))),
        max_tokens=max(16, int(args.max_tokens)),
        threads=max(1, int(args.threads)),
        n_ctx=max(256, int(args.n_ctx)),
        save_path=str(args.save).strip(),
        cooldown=max(0, int(args.cooldown)),
        dry_run=bool(getattr(args, "dry_run", False)),
        once=bool(getattr(args, "once", False)),
        mode=str(args.mode),
        answer_lang=str(args.answer_lang),
        roi=args.roi,
        select_roi=bool(getattr(args, "select_roi", False)),
        api_base=str(args.api_base).rstrip("/"),
        api_key=str(args.api_key),
        session=str(args.session).strip(),
        db_path=str(getattr(args, "db", "")).strip(),
        image_path=str(getattr(args, "image", "")).strip(),
        prompt_file=str(getattr(args, "prompt_file", "")).strip(),
        cache_path=str(getattr(args, "cache_path", "")).strip(),
        preprocess=str(getattr(args, "preprocess", "basic")),
        ocr_engine=str(getattr(args, "ocr_engine", "tesseract")),
        batch_dir=str(getattr(args, "batch_dir", "")).strip(),
        clipboard=bool(getattr(args, "clipboard", False)),
        rotate=int(getattr(args, "rotate", 0) or 0),
        auto_retry_ocr=not bool(getattr(args, "no_auto_retry_ocr", False)),
        speak=bool(getattr(args, "speak", False)),
        auth_token=str(getattr(args, "auth_token", "")).strip(),
    )
