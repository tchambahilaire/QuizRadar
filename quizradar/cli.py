from __future__ import annotations

import argparse
import os
import sys

from .config import build_parser, from_args
from .history import export_csv, export_markdown, load_history, serve_history


def _run_from_args(args: argparse.Namespace) -> None:
    from .app import run

    config = from_args(args)
    if config.backend == "gguf" and not config.dry_run and not os.path.exists(config.model):
        print(
            f"Erreur: modèle GGUF introuvable: {config.model}\n"
            "Passe --model /chemin/vers/modele.gguf ou utilise --backend ollama --model tinyllama.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    run(config)


def main() -> None:
    argv = sys.argv[1:]

    if argv and argv[0] == "run":
        args = build_parser().parse_args(argv[1:])
        _run_from_args(args)
        return

    if argv and argv[0] == "batch":
        # raccourci: quizradar batch --batch-dir ./images ...
        parser = build_parser()
        args = parser.parse_args(argv[1:])
        if not getattr(args, "batch_dir", ""):
            # permettre: quizradar batch ./dir
            # si un argument positionnel a été capturé par erreur, on gère simplement
            pass
        _run_from_args(args)
        return

    if argv and argv[0] == "export":
        p = argparse.ArgumentParser(prog="quizradar export", description="Exporter un historique JSONL (Markdown/CSV/Anki TSV)")
        p.add_argument("--input", required=True, help="Fichier JSONL d'historique")
        p.add_argument("--output", default="", help="Fichier de sortie (stdout pour markdown si vide)")
        p.add_argument("--format", choices=["md", "csv", "anki"], default="md", help="Format d'export")
        p.add_argument("--title", default="QuizRadar - Historique", help="Titre du document (Markdown)")
        args = p.parse_args(argv[1:])
        items = load_history(args.input)
        if args.format in ("csv", "anki"):
            if not args.output:
                print("Erreur: --output est requis pour l'export CSV/Anki.", file=sys.stderr)
                raise SystemExit(2)
            if args.format == "anki":
                # TSV compatible Anki: question <tab> answer
                with open(args.output, "w", encoding="utf-8") as f:
                    for it in items:
                        q = str(it.get("question","")).replace("\t"," ").replace("\n","<br>")
                        a = str(it.get("answer","")).replace("\t"," ").replace("\n","<br>")
                        f.write(f"{q}\t{a}\n")
                print(f"Exporté (Anki TSV): {args.output} ({len(items)} entrées)")
            else:
                export_csv(items, args.output)
                print(f"Exporté: {args.output} ({len(items)} entrées)")
            return
        md = export_markdown(items, title=args.title)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(md)
            print(f"Exporté: {args.output} ({len(items)} entrées)")
        else:
            print(md)
        return

    if argv and argv[0] == "serve":
        p = argparse.ArgumentParser(prog="quizradar serve", description="Tableau de bord local pour l'historique QuizRadar")
        p.add_argument("--history", required=True, help="Fichier JSONL d'historique")
        p.add_argument("--host", default="127.0.0.1", help="Hôte (défaut : 127.0.0.1)")
        p.add_argument("--port", type=int, default=8765, help="Port (défaut : 8765)")
        args = p.parse_args(argv[1:])
        serve_history(args.history, host=args.host, port=args.port)
        return

    if argv and argv[0] == "web":
        from .web import serve_web

        p = argparse.ArgumentParser(prog="quizradar web", description="Interface web locale (upload image -> OCR -> LLM)")
        p.add_argument("--host", default="127.0.0.1", help="Hôte (défaut : 127.0.0.1)")
        p.add_argument("--port", type=int, default=8000, help="Port (défaut : 8000)")
        p.add_argument("--history", default="quizradar_history.jsonl", help="Fichier JSONL pour l'historique web")
        p.add_argument("--auth-token", default=os.getenv("QUIZRADAR_AUTH_TOKEN", ""), help="Jeton d'accès (optionnel)")
        args = p.parse_args(argv[1:])
        serve_web(host=args.host, port=args.port, history_path=args.history, auth_token=args.auth_token)
        return

    if argv and argv[0] == "benchmark":
        p = argparse.ArgumentParser(prog="quizradar benchmark", description="Benchmark OCR sur un dossier d'images")
        p.add_argument("--batch-dir", required=True, help="Dossier d'images")
        p.add_argument("--lang", default="eng")
        p.add_argument("--min-conf", type=int, default=60)
        p.add_argument("--preprocess", choices=["basic", "adaptive", "none"], default="basic")
        p.add_argument("--rotate", type=int, choices=[0,90,180,270], default=0)
        args = p.parse_args(argv[1:])
        import time, cv2, pytesseract
        from pathlib import Path
        from .ocr import ocr_best_effort, rotate_image
        d = Path(args.batch_dir)
        files = sorted([p for p in d.iterdir() if p.suffix.lower() in {".png",".jpg",".jpeg",".bmp",".webp",".tif",".tiff"}])
        if not files:
            print("Aucune image trouvée.")
            return
        total=0.0; confs=[]; ok=0
        for pth in files:
            img = cv2.imread(str(pth))
            if img is None:
                print(f"[skip] {pth.name}")
                continue
            img = rotate_image(img, args.rotate)
            t0=time.time()
            text,_,conf,_mode = ocr_best_effort(img, pytesseract, args.lang, args.min_conf, preprocess=args.preprocess, auto_retry=True)
            dt=(time.time()-t0)*1000
            total+=dt; confs.append(conf); ok += 1 if text else 0
            print(f"{pth.name}\tconf={conf}\t{dt:.0f}ms\tlen={len(text)}")
        n=len(confs) or 1
        print(f"---\nimages={len(confs)} ok={ok} conf_moy={sum(confs)/n:.1f} temps_moy_ms={total/n:.0f}")
        return

    # Mode rétrocompatible : `python main.py --source ...`
    parser = build_parser()
    args = parser.parse_args(argv)
    _run_from_args(args)
