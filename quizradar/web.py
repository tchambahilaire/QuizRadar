from __future__ import annotations

import argparse
import base64
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import pytesseract

from .config import Config
from .llm import build_backend
from .ocr import extract_words, normalize_text, parse_mcq, is_question

HTML = """<!doctype html>
<html lang="fr"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>QuizRadar</title>
<style>
body{font-family:system-ui,sans-serif;margin:24px;max-width:1000px}.row{display:flex;gap:16px;flex-wrap:wrap}
.card{border:1px solid #ddd;border-radius:8px;padding:16px;flex:1;min-width:300px}
label{display:block;margin-top:8px;font-size:14px}input,select,button{width:100%;padding:8px;margin-top:4px;box-sizing:border-box}
button{cursor:pointer;margin-top:12px}pre{white-space:pre-wrap;background:#f7f7f7;padding:12px;border-radius:6px}
img{max-width:100%;border-radius:6px;margin-top:8px}.muted{color:#555;font-size:14px}
</style></head><body>
<h1>QuizRadar</h1>
<p class="muted">Charge une image (question/QCM), lance l'OCR, puis obtient une réponse via un LLM local.</p>
<div class="row"><div class="card">
<label>Image</label><input id="image" type="file" accept="image/*"/><img id="preview" style="display:none"/>
<label>Moteur</label><select id="backend"><option value="gguf">gguf</option><option value="ollama">ollama</option><option value="openai">openai</option></select>
<label>Modèle (chemin GGUF / nom Ollama / modèle API)</label><input id="model" value="tinyllama"/>
<label>Langue OCR</label><input id="lang" value="eng"/>
<label>Confiance OCR min.</label><input id="min_conf" type="number" value="60"/>
<label>Mode</label><select id="mode"><option value="short">court</option><option value="explain">expliqué</option><option value="mcq-only">qcm uniquement</option></select>
<button id="run">Analyser</button><p id="status" class="muted"></p></div>
<div class="card"><h3>Texte détecté</h3><pre id="text"></pre><h3>Réponse</h3><pre id="answer"></pre></div></div>
<script>
const imgIn=document.getElementById('image'),preview=document.getElementById('preview'),statusEl=document.getElementById('status');let imageBase64=null;
imgIn.addEventListener('change',()=>{const f=imgIn.files[0];if(!f)return;const r=new FileReader();r.onload=()=>{imageBase64=r.result;preview.src=r.result;preview.style.display='block';};r.readAsDataURL(f);});
document.getElementById('run').addEventListener('click',async()=>{if(!imageBase64){statusEl.textContent='Choisis une image.';return;}statusEl.textContent='Analyse en cours...';document.getElementById('text').textContent='';document.getElementById('answer').textContent='';try{const res=await fetch('/analyze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image_base64:imageBase64,backend:document.getElementById('backend').value,model:document.getElementById('model').value,lang:document.getElementById('lang').value,min_conf:parseInt(document.getElementById('min_conf').value||'60',10),mode:document.getElementById('mode').value})});const data=await res.json();if(!res.ok) throw new Error(data.error||'Erreur');document.getElementById('text').textContent=data.text||'(aucun texte)';let ans=data.answer||'';if(data.options&&data.options.length){ans='Options détectées:\\n'+data.options.map(o=>o.key+'. '+o.text).join('\\n')+'\\n\\n'+ans;}document.getElementById('answer').textContent=ans;statusEl.textContent='Terminé ('+(data.kind||'unknown')+').';}catch(e){statusEl.textContent='Erreur: '+e.message;}});
</script></body></html>"""


def decode_data_url(data_url: str):
    if "," not in data_url:
        raise ValueError("Image invalide")
    _, b64 = data_url.split(",", 1)
    raw = base64.b64decode(b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Impossible de décoder l'image")
    return image


class Handler(BaseHTTPRequestHandler):
    server_version = "QuizRadarAI/1.0"

    def _send_json(self, status: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path in ("/", "/index.html"):
            body = HTML.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Introuvable"})

    def do_POST(self):  # noqa: N802
        if self.path != "/analyze":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Introuvable"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            image = decode_data_url(payload.get("image_base64", ""))
            backend_name = payload.get("backend", "ollama")
            model = (payload.get("model") or "tinyllama").strip()
            lang = payload.get("lang", "eng")
            min_conf = int(payload.get("min_conf", 60))
            mode = payload.get("mode", "short")

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (3, 3), 0)
            gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
            data = pytesseract.image_to_data(gray, lang=lang, output_type=pytesseract.Output.DICT)
            text, _ = extract_words(data, min_conf)
            parsed = parse_mcq(text)
            kind = "qcm" if parsed else ("question" if is_question(text) else "texte")
            options = parsed.get("options", []) if parsed else []

            if not text:
                self._send_json(HTTPStatus.OK, {"text": "", "answer": "Aucun texte détecté.", "kind": kind, "options": options})
                return

            config = Config(
                source="", backend=backend_name, model=model, lang=lang, frame_skip=30,
                min_conf=min_conf, max_tokens=256, threads=4, n_ctx=2048, save_path="", cooldown=0,
                mode=mode,
            )
            backend = self.server.backends.get((backend_name, model))  # type: ignore[attr-defined]
            if backend is None:
                backend = build_backend(config)
                self.server.backends[(backend_name, model)] = backend  # type: ignore[attr-defined]
            answer = backend.ask(text)
            self._send_json(HTTPStatus.OK, {"text": text, "answer": answer, "kind": kind, "options": options})
        except pytesseract.TesseractNotFoundError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Tesseract OCR introuvable. Installe-le et vérifie le PATH."})
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def log_message(self, format, *args):  # noqa: A003
        print("[quizradar-web]", format % args)


def serve_web(host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), Handler)
    server.backends = {}  # type: ignore[attr-defined]
    print(f"QuizRadar web sur http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nArrêt du serveur.")
    finally:
        server.server_close()
