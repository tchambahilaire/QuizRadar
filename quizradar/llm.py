from __future__ import annotations

import json
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol

from .config import Config
from .ocr import parse_mcq


class LLMBackend(Protocol):
    name: str

    def ask(self, question: str) -> str: ...


def load_prompt_template(path: str) -> str:
    p = Path(path)
    if not p.exists():
        raise RuntimeError(f"Fichier de prompt introuvable : {path}")
    return p.read_text(encoding="utf-8").strip()


def build_prompt(question: str, mode: str = "short", answer_lang: str = "auto", custom_template: str = "") -> str:
    parsed = parse_mcq(question)
    if parsed:
        options = "\n".join(f"{o['key']}. {o['text']}" for o in parsed["options"])
        body = f"Question:\n{parsed['question']}\n\nOptions:\n{options}"
    else:
        body = f"Question:\n{question}"

    if custom_template:
        # placeholders disponibles: {question} {body} {mode} {lang}
        return custom_template.format(question=question, body=body, mode=mode, lang=answer_lang)

    if mode == "mcq-only":
        style = "Réponds uniquement par la lettre de l'option correcte. Si ce n'est pas un QCM, réponds en un mot ou une phrase minimale."
    elif mode == "explain":
        style = "Réponds avec la bonne option/réponse puis une explication claire en quelques phrases."
    else:
        style = "Réponds de façon claire et concise. Si c'est un QCM, indique la bonne option puis une courte justification."

    if answer_lang == "fr":
        lang_rule = "Réponds en français."
    elif answer_lang == "en":
        lang_rule = "Answer in English."
    else:
        lang_rule = "Réponds dans la langue de la question quand c'est possible."

    return (
        "Tu es un assistant de quiz. "
        f"{style} {lang_rule} "
        "Si le texte OCR est ambigu, signale brièvement l'ambiguïté.\n\n"
        f"{body}"
    )


def validate_mcq_answer(answer: str, parsed: dict | None) -> str:
    """Si QCM détecté, s'assure que la réponse commence par une lettre valide quand possible."""
    if not parsed:
        return answer.strip()
    valid = {o["key"].upper() for o in parsed.get("options", [])}
    a = (answer or "").strip()
    if not a:
        return a
    # cherche une lettre A-E isolée
    m = re.match(r"^\s*([A-Ea-e])\b", a)
    if m and m.group(1).upper() in valid:
        return a
    # cherche une lettre valide dans le texte
    m2 = re.search(r"\b([A-Ea-e])\b", a)
    if m2 and m2.group(1).upper() in valid:
        # normalise en préfixant
        letter = m2.group(1).upper()
        if not a.upper().startswith(letter):
            return f"{letter}. {a}"
    return a


class GGUFBackend:
    name = "gguf"

    def __init__(self, config: Config) -> None:
        try:
            from llama_cpp import Llama  # type: ignore
        except Exception as exc:  # pragma: no cover - import guard
            raise RuntimeError(
                "Le moteur GGUF nécessite `llama-cpp-python`. Installe-le avec : pip install llama-cpp-python"
            ) from exc

        self._max_tokens = config.max_tokens
        self._mode = config.mode
        self._answer_lang = config.answer_lang
        self._prompt_template = load_prompt_template(config.prompt_file) if config.prompt_file else ""
        self._llm = Llama(
            model_path=config.model,
            n_ctx=config.n_ctx,
            n_threads=config.threads,
            verbose=False,
        )

    def ask(self, question: str) -> str:
        prompt = f"[INST] {build_prompt(question, self._mode, self._answer_lang, self._prompt_template)} [/INST]"
        output = self._llm(prompt, max_tokens=self._max_tokens, stop=["</s>"])
        answer = str(output["choices"][0]["text"]).strip()
        return validate_mcq_answer(answer, parse_mcq(question)) if self._mode == "mcq-only" else answer


class OllamaBackend:
    name = "ollama"

    def __init__(self, config: Config) -> None:
        self._model = config.model
        self._timeout = 120
        self._mode = config.mode
        self._answer_lang = config.answer_lang
        self._prompt_template = load_prompt_template(config.prompt_file) if config.prompt_file else ""

    def ask(self, question: str) -> str:
        prompt = build_prompt(question, self._mode, self._answer_lang, self._prompt_template)
        result = subprocess.run(
            ["ollama", "run", self._model, prompt],
            capture_output=True,
            text=True,
            timeout=self._timeout,
            check=False,
        )
        if result.returncode != 0:
            err = result.stderr.strip() or f"ollama s'est terminé avec le code {result.returncode}"
            raise RuntimeError(err)
        answer = result.stdout.strip()
        return validate_mcq_answer(answer, parse_mcq(question)) if self._mode == "mcq-only" else answer


class OpenAICompatibleBackend:
    name = "openai"

    def __init__(self, config: Config) -> None:
        self._model = config.model
        self._api_base = config.api_base.rstrip("/")
        self._api_key = config.api_key
        self._max_tokens = config.max_tokens
        self._mode = config.mode
        self._answer_lang = config.answer_lang
        self._prompt_template = load_prompt_template(config.prompt_file) if config.prompt_file else ""

    def ask(self, question: str) -> str:
        url = f"{self._api_base}/chat/completions"
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": "Tu es un assistant de quiz fiable et concis."},
                {"role": "user", "content": build_prompt(question, self._mode, self._answer_lang, self._prompt_template)},
            ],
            "temperature": 0.2,
            "max_tokens": self._max_tokens,
        }
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"API HTTP {exc.code}: {body[:300]}") from exc
        except Exception as exc:
            raise RuntimeError(f"Erreur lors de l'appel à l'API compatible OpenAI : {exc}") from exc

        obj = json.loads(raw)
        choices = obj.get("choices") or []
        if not choices:
            raise RuntimeError("Réponse API invalide: aucun choix retourné.")
        message = choices[0].get("message") or {}
        answer = str(message.get("content", "")).strip()
        return validate_mcq_answer(answer, parse_mcq(question)) if self._mode == "mcq-only" else answer


class NoopBackend:
    """Utilisé pour le mode --dry-run (OCR/détection uniquement)."""

    name = "dry-run"

    def __init__(self, config: Config | None = None) -> None:
        self._mode = config.mode if config else "short"

    def ask(self, question: str) -> str:
        parsed = parse_mcq(question)
        if parsed:
            keys = ", ".join(o["key"] for o in parsed["options"])
            return f"[dry-run] QCM détecté ({keys}). Aucun appel LLM."
        return "[dry-run] Question détectée. Aucun appel LLM."


def build_backend(config: Config) -> LLMBackend:
    if config.backend == "gguf":
        return GGUFBackend(config)
    if config.backend == "ollama":
        return OllamaBackend(config)
    if config.backend == "openai":
        return OpenAICompatibleBackend(config)
    raise ValueError(f"Moteur inconnu : {config.backend}")
