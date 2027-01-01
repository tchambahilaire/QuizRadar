from __future__ import annotations

import base64
import json
import os
import uuid
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import pytesseract

from .config import Config
from .history import filter_history, load_history, summarize_history
from .llm import NoopBackend, build_backend
from .ocr import is_question, ocr_best_effort, parse_mcq, rotate_image

HTML = """<!doctype html>
<html lang="fr"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>QuizRadar</title>
<style>
body{font-family:system-ui,sans-serif;margin:24px;max-width:1150px;background:#fafafa;color:#111}
.row{display:flex;gap:16px;flex-wrap:wrap}.card{border:1px solid #ddd;border-radius:10px;padding:16px;flex:1;min-width:320px;background:#fff}
label{display:block;margin-top:8px;font-size:14px}input,select,button,textarea{width:100%;padding:8px;margin-top:4px;box-sizing:border-box}
button{cursor:pointer;margin-top:12px}pre{white-space:pre-wrap;background:#f7f7f7;padding:12px;border-radius:6px;min-height:48px}
img{max-width:100%;border-radius:6px;margin-top:8px}.muted{color:#555;font-size:13px}.inline{display:flex;gap:8px}.inline>*{flex:1}
#drop{border:2px dashed #bbb;border-radius:8px;padding:14px;text-align:center;margin-top:8px;background:#fcfcfc}
#drop.drag{border-color:#2b6cb0;background:#eef6ff}.small{font-size:12px;color:#666}.actions{display:flex;gap:8px;flex-wrap:wrap}.actions button{margin-top:8px;flex:1}
a{color:#2b6cb0}.pill{display:inline-block;padding:2px 8px;border-radius:999px;background:#eee;font-size:12px}
</style></head><body>
<h1>QuizRadar</h1>
<p class="muted">Charge/colle une image (question/QCM), lance l'OCR, puis obtient une réponse via un LLM local. <a href="/history" target="_blank">Historique</a></p>
<div class="row"><div class="card">
<div id="drop">Glisse-dépose une image ici, ou colle (Ctrl+V). Multi-images supporté (traitement séquentiel).</div>
<label>Image(s)</label><input id="image" type="file" accept="image/*" multiple/><img id="preview" style="display:none"/>
<div class="inline"><div><label>Moteur</label><select id="backend"><option value="ollama">ollama</option><option value="gguf">gguf</option><option value="openai">openai</option></select></div>
<div><label>Mode</label><select id="mode"><option value="short">court</option><option value="explain">expliqué</option><option value="mcq-only">qcm uniquement</option></select></div></div>
<label>Modèle (chemin GGUF / nom Ollama / modèle API)</label><input id="model" value="tinyllama"/>
<div class="inline"><div><label>Langue OCR</label><input id="lang" value="eng"/></div><div><label>Confiance min.</label><input id="min_conf" type="number" value="60"/></div></div>
<div class="inline"><div><label>Langue réponse</label><select id="answer_lang"><option value="auto">auto</option><option value="fr">fr</option><option value="en">en</option></select></div>
<div><label>Prétraitement</label><select id="preprocess"><option value="basic">basic</option><option value="adaptive">adaptive</option><option value="none">none</option></select></div></div>
<div class="inline"><div><label>Rotation</label><select id="rotate"><option value="0">0°</option><option value="90">90°</option><option value="180">180°</option><option value="270">270°</option></select></div>
<div><label>Crop ROI (x,y,w,h, optionnel)</label><input id="crop" placeholder="ex: 100,120,800,300"/></div></div>
<label>API base (backend openai)</label><input id="api_base" value="http://127.0.0.1:1234/v1"/>
<label>API key (optionnel)</label><input id="api_key" value="" placeholder="sk-..."/>
<label>Jeton d'accès (si serveur protégé)</label><input id="auth_token" value="" placeholder="token"/>
<div class="inline"><label style="display:flex;gap:8px;align-items:center;margin-top:10px"><input id="dry_run" type="checkbox" style="width:auto;margin:0"/>Dry-run (OCR seul)</label>
<label style="display:flex;gap:8px;align-items:center;margin-top:10px"><input id="save_history" type="checkbox" checked style="width:auto;margin:0"/>Sauver l'historique</label></div>
<label style="display:flex;gap:8px;align-items:center;margin-top:10px"><input id="auto_retry" type="checkbox" checked style="width:auto;margin:0"/>Retry OCR auto (multi-prétraitements)</label>
<button id="run">Analyser</button><p id="status" class="muted"></p></div>
<div class="card"><h3>Texte détecté <span id="meta" class="small"></span></h3><pre id="text"></pre>
<div class="actions"><button id="copyText" type="button">Copier le texte</button><button id="copyAns" type="button">Copier la réponse</button><button id="downloadJson" type="button">Télécharger JSON</button></div>
<h3>Réponse</h3><pre id="answer"></pre>
<p class="muted">Astuce: le bouton "Analyser" traite toutes les images sélectionnées et affiche le dernier résultat.</p></div></div>
<script>
const imgIn=document.getElementById('image'),preview=document.getElementById('preview'),statusEl=document.getElementById('status'),drop=document.getElementById('drop');
let imageDataUrls=[],lastResult=null;
function setImages(files){imageDataUrls=[];const arr=[...files].filter(f=>f && f.type.startsWith('image/'));if(!arr.length) return;let done=0;for(const f of arr){const r=new FileReader();r.onload=()=>{imageDataUrls.push(r.result);done++;if(done===1){preview.src=r.result;preview.style.display='block';}statusEl.textContent=arr.length+' image(s) prête(s).';};r.readAsDataURL(f);}}
imgIn.addEventListener('change',()=>setImages(imgIn.files));
drop.addEventListener('dragover',e=>{e.preventDefault();drop.classList.add('drag');});
drop.addEventListener('dragleave',()=>drop.classList.remove('drag'));
drop.addEventListener('drop',e=>{e.preventDefault();drop.classList.remove('drag');setImages(e.dataTransfer.files);});
document.addEventListener('paste',e=>{const items=(e.clipboardData||{}).items||[];const files=[];for(const it of items){if(it.type&&it.type.startsWith('image/')){const f=it.getAsFile();if(f) files.push(f);}}if(files.length) setImages(files);});
async function copyText(t){try{await navigator.clipboard.writeText(t||'');statusEl.textContent='Copié.';}catch(e){statusEl.textContent='Copie impossible.';}}
document.getElementById('copyText').onclick=()=>copyText(document.getElementById('text').textContent);
document.getElementById('copyAns').onclick=()=>copyText(document.getElementById('answer').textContent);
document.getElementById('downloadJson').onclick=()=>{if(!lastResult){statusEl.textContent='Aucun résultat.';return;}const blob=new Blob([JSON.stringify(lastResult,null,2)],{type:'application/json'});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='quizradar-result.json';a.click();};
document.getElementById('run').addEventListener('click',async()=>{
  if(!imageDataUrls.length){statusEl.textContent='Choisis une image.';return;}
  const results=[];
  for(let i=0;i<imageDataUrls.length;i++){
    statusEl.textContent='Analyse '+(i+1)+'/'+imageDataUrls.length+'...';
    try{
      const res=await fetch('/analyze',{method:'POST',headers:{'Content-Type':'application/json','X-QuizRadar-Token':document.getElementById('auth_token').value||''},body:JSON.stringify({
        image_base64:imageDataUrls[i],backend:document.getElementById('backend').value,model:document.getElementById('model').value,lang:document.getElementById('lang').value,
        min_conf:parseInt(document.getElementById('min_conf').value||'60',10),mode:document.getElementById('mode').value,answer_lang:document.getElementById('answer_lang').value,
        api_base:document.getElementById('api_base').value,api_key:document.getElementById('api_key').value,dry_run:document.getElementById('dry_run').checked,
        save_history:document.getElementById('save_history').checked,preprocess:document.getElementById('preprocess').value,rotate:parseInt(document.getElementById('rotate').value||'0',10),
        crop:document.getElementById('crop').value||'',auto_retry_ocr:document.getElementById('auto_retry').checked
      })});
      const data=await res.json(); if(!res.ok) throw new Error(data.error||'Erreur'); results.push(data); lastResult=data;
      document.getElementById('text').textContent=data.text||'(aucun texte)';
      let ans=data.answer||''; if(data.options&&data.options.length){ans='Options détectées:\\n'+data.options.map(o=>o.key+'. '+o.text).join('\\n')+'\\n\\n'+ans;}
      document.getElementById('answer').textContent=ans;
      document.getElementById('meta').textContent=data.kind?('['+data.kind+(data.confidence!=null?', conf='+data.confidence:'')+(data.preprocess_used?', pre='+data.preprocess_used:'')+']'):'';
    }catch(e){statusEl.textContent='Erreur: '+e.message; return;}
  }
  lastResult = results.length===1 ? results[0] : {results};
  statusEl.textContent='Terminé ('+results.length+' image(s)).';
});
</script></body></html>"""


def decode_data_url(data_url: str):
    if "," not in data_url:
        raise ValueError("Image invalide (data URL attendue)")
    _, b64 = data_url.split(",", 1)
    raw = base64.b64decode(b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Impossible de décoder l'image")
    return image


def _append_history(path: str, record: dict) -> None:
    from .app import _save_record_jsonl
    _save_record_jsonl(path, record)


def _rewrite_history(path: str, items: list[dict]) -> None:
    from pathlib import Path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def _esc(s: str) -> str:
    return (str(s) if s is not None else "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _parse_crop(value: str):
    v = (value or "").strip()
    if not v:
        return None
    parts = [p.strip() for p in v.split(",")]
    if len(parts) != 4:
        return None
    try:
        x, y, w, h = [int(p) for p in parts]
    except Exception:
        return None
    if w <= 0 or h <= 0:
        return None
    return (max(0, x), max(0, y), w, h)


class Handler(BaseHTTPRequestHandler):
    server_version = "QuizRadarAI/1.0"

    def _auth_ok(self) -> bool:
        token = getattr(self.server, "auth_token", "")  # type: ignore[attr-defined]
        if not token:
            return True
        got = self.headers.get("X-QuizRadar-Token", "")
        if not got:
            # query token
            parsed = urlparse(self.path)
            got = (parse_qs(parsed.query).get("token") or [""])[0]
        return got == token

    def _require_auth(self) -> bool:
        if self._auth_ok():
            return True
        self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Non autorisé (token manquant/invalide)."})
        return False

    def _send_json(self, status: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status: int, html: str):
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send_html(HTTPStatus.OK, HTML)
            return
        if parsed.path == "/history":
            if not self._require_auth():
                return
            self._handle_history(parsed)
            return
        if parsed.path == "/api/history":
            if not self._require_auth():
                return
            history_path = getattr(self.server, "history_path", "quizradar_history.jsonl")  # type: ignore[attr-defined]
            items = load_history(history_path)
            self._send_json(HTTPStatus.OK, {"summary": summarize_history(items), "items": items[-300:]})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Introuvable"})

    def _handle_history(self, parsed):
        history_path = getattr(self.server, "history_path", "quizradar_history.jsonl")  # type: ignore[attr-defined]
        params = parse_qs(parsed.query)
        query = (params.get("q") or [""])[0]
        session = (params.get("session") or [""])[0]
        backend = (params.get("backend") or [""])[0]
        items = load_history(history_path)
        filtered = filter_history(items, query=query, session=session, backend=backend)
        summary = summarize_history(filtered)
        rows = []
        for idx, item in enumerate(reversed(filtered[-300:])):
            q = str(item.get("question", ""))
            a = str(item.get("answer", ""))
            item_id = str(item.get("id", ""))
            feedback = str(item.get("feedback", ""))
            meta = f"{item.get('ts','')} | {item.get('backend','')} {item.get('model','')} | {item.get('kind','')} | conf={item.get('confidence','')} | {feedback or 'sans avis'}"
            fb = ""
            if item_id:
                fb = f"""<div class='fb'><button onclick="fb('{_esc(item_id)}','correct')">Correct</button> <button onclick="fb('{_esc(item_id)}','incorrect')">Incorrect</button></div>"""
            rows.append(f"<tr><td><div class='meta'>{_esc(meta)}</div><div class='q'>{_esc(q)}</div>{fb}</td><td><pre>{_esc(a)}</pre></td></tr>")
        html = f"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>QuizRadar - Historique</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;max-width:1200px}}table{{width:100%;border-collapse:collapse}}th,td{{border-top:1px solid #ddd;padding:10px;vertical-align:top;text-align:left}}.meta{{color:#666;font-size:12px;margin-bottom:4px}}pre{{white-space:pre-wrap;margin:0}}.q{{white-space:pre-wrap}}.filters input,.filters select{{padding:6px}}.fb button{{margin-top:6px;margin-right:6px}}</style></head>
<body><h1>Historique QuizRadar</h1><p><a href="/">← Retour</a> | Source: {_esc(history_path)}</p>
<p>Total: <b>{summary['total']}</b> | Cache: <b>{summary['cached']}</b> | Latence moy.: <b>{summary['avg_latency_ms']}ms</b></p>
<form class="filters" method="get"><input name="q" placeholder="Rechercher" value="{_esc(query)}"/> <input name="session" placeholder="Session" value="{_esc(session)}"/> <input name="backend" placeholder="Backend" value="{_esc(backend)}"/> <button type="submit">Filtrer</button></form>
<p><button onclick="clearHist()">Vider l'historique</button> <span id="msg" class="meta"></span></p>
<table><thead><tr><th>Question</th><th>Réponse</th></tr></thead><tbody>{''.join(rows) if rows else '<tr><td colspan=2>Aucune entrée.</td></tr>'}</tbody></table>
<script>
const tok=new URLSearchParams(location.search).get('token')||'';\nasync function fb(id, value){{const r=await fetch('/api/feedback',{{method:'POST',headers:{{'Content-Type':'application/json','X-QuizRadar-Token':tok}},body:JSON.stringify({{id,feedback:value}})}});document.getElementById('msg').textContent=r.ok?'Avis enregistré.':'Erreur'; if(r.ok) location.reload();}}
async function clearHist(){{if(!confirm('Vider tout l\\'historique ?')) return; const r=await fetch('/api/history/clear',{{method:'POST',headers:{{'X-QuizRadar-Token':tok}}}}); if(r.ok) location.reload(); else document.getElementById('msg').textContent='Erreur';}}
</script></body></html>"""
        self._send_html(HTTPStatus.OK, html)

    def do_POST(self):  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/api/history/clear":
            if not self._require_auth():
                return
            history_path = getattr(self.server, "history_path", "quizradar_history.jsonl")  # type: ignore[attr-defined]
            _rewrite_history(history_path, [])
            self._send_json(HTTPStatus.OK, {"ok": True})
            return
        if parsed.path == "/api/feedback":
            if not self._require_auth():
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                item_id = str(payload.get("id", ""))
                feedback = str(payload.get("feedback", ""))
                if feedback not in ("correct", "incorrect", ""):
                    raise ValueError("feedback invalide")
                history_path = getattr(self.server, "history_path", "quizradar_history.jsonl")  # type: ignore[attr-defined]
                items = load_history(history_path)
                found = False
                for item in items:
                    if str(item.get("id", "")) == item_id and item_id:
                        item["feedback"] = feedback
                        found = True
                if found:
                    _rewrite_history(history_path, items)
                self._send_json(HTTPStatus.OK, {"ok": found})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if parsed.path != "/analyze":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Introuvable"})
            return
        if not self._require_auth():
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
            answer_lang = payload.get("answer_lang", "auto")
            api_base = payload.get("api_base", "http://127.0.0.1:1234/v1")
            api_key = payload.get("api_key", "")
            dry_run = bool(payload.get("dry_run", False))
            save_history = bool(payload.get("save_history", True))
            preprocess_mode = payload.get("preprocess", "basic")
            rotate = int(payload.get("rotate", 0) or 0)
            crop = _parse_crop(payload.get("crop", ""))
            auto_retry = bool(payload.get("auto_retry_ocr", True))

            if crop:
                x, y, w, h = crop
                H, W = image.shape[:2]
                x = max(0, min(x, W - 1)); y = max(0, min(y, H - 1))
                w = max(1, min(w, W - x)); h = max(1, min(h, H - y))
                image = image[y:y+h, x:x+w]
            image = rotate_image(image, rotate)

            text, _, conf, used_mode = ocr_best_effort(image, pytesseract, lang, min_conf, preprocess=preprocess_mode, auto_retry=auto_retry)
            parsed = parse_mcq(text)
            kind = "qcm" if parsed else ("question" if is_question(text) else "texte")
            options = parsed.get("options", []) if parsed else []

            if not text:
                self._send_json(HTTPStatus.OK, {"text": "", "answer": "Aucun texte détecté.", "kind": kind, "options": options, "confidence": conf, "preprocess_used": used_mode})
                return

            config = Config(
                source="web", backend=backend_name, model=model, lang=lang, frame_skip=30,
                min_conf=min_conf, max_tokens=256, threads=4, n_ctx=2048, save_path="", cooldown=0,
                mode=mode, answer_lang=answer_lang, api_base=api_base, api_key=api_key, dry_run=dry_run,
                preprocess=preprocess_mode, rotate=0, auto_retry_ocr=auto_retry,
            )
            if dry_run:
                backend = NoopBackend(config)
            else:
                cache_key = (backend_name, model, api_base, api_key, mode, answer_lang)
                backend = self.server.backends.get(cache_key)  # type: ignore[attr-defined]
                if backend is None:
                    backend = build_backend(config)
                    self.server.backends[cache_key] = backend  # type: ignore[attr-defined]
            answer = backend.ask(text)

            record = {
                "id": uuid.uuid4().hex[:10],
                "ts": datetime.now(timezone.utc).isoformat(),
                "session": "web",
                "source": "web-upload",
                "backend": getattr(backend, "name", backend_name),
                "model": model,
                "mode": mode,
                "question": text,
                "answer": answer,
                "cached": False,
                "latency_ms": 0,
                "parsed_mcq": parsed,
                "kind": kind,
                "confidence": conf,
                "preprocess_used": used_mode,
                "feedback": "",
            }
            if save_history:
                history_path = getattr(self.server, "history_path", "quizradar_history.jsonl")  # type: ignore[attr-defined]
                _append_history(history_path, record)

            self._send_json(HTTPStatus.OK, {"text": text, "answer": answer, "kind": kind, "options": options, "confidence": conf, "preprocess_used": used_mode, "record": record})
        except pytesseract.TesseractNotFoundError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Tesseract OCR introuvable. Installe-le et vérifie le PATH."})
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def log_message(self, format, *args):  # noqa: A003
        print("[quizradar-web]", format % args)


def serve_web(host: str = "127.0.0.1", port: int = 8000, history_path: str = "quizradar_history.jsonl", auth_token: str = "") -> None:
    server = ThreadingHTTPServer((host, port), Handler)
    server.backends = {}  # type: ignore[attr-defined]
    server.history_path = history_path  # type: ignore[attr-defined]
    server.auth_token = auth_token  # type: ignore[attr-defined]
    print(f"QuizRadar web sur http://{host}:{port} (historique: {history_path})")
    if auth_token:
        print("Protection par jeton activée.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nArrêt du serveur.")
    finally:
        server.server_close()
