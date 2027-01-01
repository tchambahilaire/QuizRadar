# QuizRadar

Assistant local Python pour lire une question/QCM (image, webcam, caméra IP, écran ou presse-papiers), extraire le texte par OCR, puis répondre via un LLM local.

## Fonctionnalités

- **Entrées** : image (`--image`), dossier en lot (`--batch-dir`), presse-papiers (`--clipboard`), webcam / caméra IP, capture d’écran (`--source screen`)
- **OCR Tesseract** : prétraitement configurable (`basic|adaptive|none`), retry auto multi-prétraitements, rotation, confiance moyenne, post-traitement léger, détection heuristique de **questions** et **QCM** (A–E, 1–4, Vrai/Faux)
- **Moteurs LLM** : `gguf` (llama.cpp), `ollama`, `openai` (API compatible)
- **Modes** : `short`, `explain`, `mcq-only` + `--dry-run` + validation de la lettre en mode QCM
- **Prompt personnalisable** : `--prompt-file` (placeholders `{question} {body} {mode} {lang}`)
- **Cache** : cache en mémoire + cache persistant (`--cache-path`)
- **Historique** : JSONL / SQLite, export Markdown/CSV, dashboard local
- **Interface web locale** : upload/drag&drop/collage (multi-images), crop/rotation, options complètes, copie/export JSON, historique intégré (`/history`) avec feedback correct/incorrect + suppression, protection par jeton optionnelle

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Prérequis : Tesseract OCR installé (`tesseract` dans le PATH). Pour GGUF, un modèle `.gguf` local ; pour Ollama, un modèle téléchargé (`ollama pull tinyllama`).

## Utilisation

### Image / lot / presse-papiers

```bash
python -m quizradar --image ./question.png --backend ollama --model tinyllama
python -m quizradar --image ./question.png --backend gguf --model ./model.gguf
python -m quizradar --batch-dir ./captures --backend ollama --model tinyllama --save out.jsonl
python -m quizradar --clipboard --backend ollama --model tinyllama
```

### Vidéo / webcam / écran

```bash
python -m quizradar --source 0 --backend ollama --model tinyllama
python -m quizradar --source "http://<ip-phone>:8080/video" --backend ollama --model tinyllama
python -m quizradar --source screen --select-roi --backend ollama --model tinyllama
```

Raccourcis vidéo : `q` quitter.

### Web (envoi d'image)

```bash
python -m quizradar web --host 127.0.0.1 --port 8000 --history quizradar_history.jsonl
# ou
python webapp.py
```

L’UI web permet : drag&drop / collage Ctrl+V, choix backend/modèle/langue/mode, `dry-run`, sauvegarde historique, copie et téléchargement JSON.

### Historique / dashboard / export

```bash
python -m quizradar run --source 0 --backend ollama --model tinyllama --save history.jsonl --cache-path .quizcache.json
python -m quizradar export --input history.jsonl --format md --output history.md
python -m quizradar export --input history.jsonl --format anki --output deck.tsv
python -m quizradar serve --history history.jsonl --port 8765
```

## Options utiles

- `--lang eng+fra` : langue OCR
- `--min-conf 60` : confiance OCR minimale
- `--frame-skip 30` : fréquence OCR (vidéo)
- `--roi x,y,w,h` / `--select-roi` : zone d’analyse
- `--mode short|explain|mcq-only` : style de réponse
- `--answer-lang auto|fr|en` : langue de réponse
- `--preprocess basic|adaptive|none` : prétraitement OCR
- `--rotate 0|90|180|270` : rotation image
- `--no-auto-retry-ocr` : désactiver le retry OCR auto
- `--prompt-file prompt.txt` : prompt personnalisé
- `--cache-path .quizcache.json` : cache persistant des réponses
- `--speak` : lecture vocale de la réponse (best-effort)
- `--dry-run` : détection sans appel LLM

## Benchmark OCR

```bash
python -m quizradar benchmark --batch-dir ./captures --lang eng+fra
```

Config env : voir `.env.example`.

## Docker

```bash
docker build -t quizradar .
docker run --rm -p 8000:8000 quizradar
```

> Note : pour utiliser Ollama/GGUF depuis Docker, montez vos modèles et/ou pointez vers un service accessible.

## Structure

```text
quizradar/           # package principal (CLI, OCR, LLM, web, historique)
main.py              # wrapper CLI compatible
webapp.py            # wrapper web
tests/               # tests unitaires (unittest)
.github/workflows/   # CI
Dockerfile           # image avec Tesseract
```

## Développement

```bash
python -m unittest discover -s tests -v
```

## Licence

MIT — voir `LICENSE`. Auteur : TCHAMBA HILAIRE RODIN.
