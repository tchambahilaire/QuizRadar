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

    if argv and argv[0] == "export":
        p = argparse.ArgumentParser(prog="quizradar export", description="Exporter un historique JSONL (Markdown ou CSV)")
        p.add_argument("--input", required=True, help="Fichier JSONL d'historique")
        p.add_argument("--output", default="", help="Fichier de sortie (stdout pour markdown si vide)")
        p.add_argument("--format", choices=["md", "csv"], default="md", help="Format d'export")
        p.add_argument("--title", default="QuizRadar - Historique", help="Titre du document (Markdown)")
        args = p.parse_args(argv[1:])
        items = load_history(args.input)
        if args.format == "csv":
            if not args.output:
                print("Erreur: --output est requis pour l'export CSV.", file=sys.stderr)
                raise SystemExit(2)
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
        args = p.parse_args(argv[1:])
        serve_web(host=args.host, port=args.port)
        return

    # Mode rétrocompatible : `python main.py --source ...`
    parser = build_parser()
    args = parser.parse_args(argv)
    _run_from_args(args)
