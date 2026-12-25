# QuizRadar

Assistant local Python pour lire une question/QCM (image, webcam, caméra IP ou écran), extraire le texte par OCR, puis répondre via un LLM local.

## Fonctionnalités

- Entrées : **image** (`--image`), **webcam / caméra IP**, **capture d’écran** (`--source screen`)
- OCR Tesseract avec détection heuristique de **questions** et **QCM** (A/B/C/D)
- Moteurs LLM : `gguf` (llama.cpp), `ollama`, `openai` (API compatible)
- Modes : `short`, `explain`, `mcq-only` + `--dry-run`
- Historique : JSONL / SQLite, export Markdown/CSV, dashboard local
- Interface web locale pour l'envoi d'image (`quizradar web`)

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Prérequis : Tesseract OCR installé (`tesseract` dans le PATH). Pour GGUF, un modèle `.gguf` local ; pour Ollama, un modèle téléchargé (`ollama pull tinyllama`).

## Utilisation

### Image (QCM/question)

```bash
python -m quizradar --image ./question.png --backend ollama --model tinyllama
python main.py --image ./question.png --backend gguf --model ./model.gguf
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
python -m quizradar web --host 127.0.0.1 --port 8000
# ou
python webapp.py
```

### Historique / dashboard

```bash
python -m quizradar run --source 0 --backend ollama --model tinyllama --save history.jsonl
python -m quizradar export --input history.jsonl --format md --output history.md
python -m quizradar serve --history history.jsonl --port 8765
```

## Options utiles

- `--lang eng+fra` : langue OCR
- `--min-conf 60` : confiance OCR minimale
- `--frame-skip 30` : fréquence OCR (vidéo)
- `--roi x,y,w,h` / `--select-roi` : zone d’analyse
- `--mode short|explain|mcq-only`
- `--answer-lang auto|fr|en`
- `--dry-run` : détection sans appel LLM

Config env : voir `.env.example`.

## Structure

```text
quizradar/           # package principal (CLI, OCR, LLM, web, historique)
main.py            # wrapper CLI compatible
webapp.py          # wrapper web
tests/             # tests
```

## Licence

MIT — voir `LICENSE`. Auteur : TCHAMBA HILAIRE RODIN.
