from __future__ import annotations

import csv
import json
from collections import Counter
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


def load_history(path: str) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    items: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            items.append(obj)
    return items


def summarize_history(items: list[dict[str, Any]]) -> dict[str, Any]:
    backends = Counter(str(i.get("backend", "?")) for i in items)
    sessions = Counter(str(i.get("session", "")) for i in items if i.get("session"))
    cached = sum(1 for i in items if i.get("cached"))
    latencies = [int(i.get("latency_ms", 0)) for i in items if int(i.get("latency_ms", 0) or 0) > 0]
    avg_latency = (sum(latencies) / len(latencies)) if latencies else 0
    return {
        "total": len(items),
        "cached": cached,
        "backends": dict(backends),
        "sessions": len(sessions),
        "avg_latency_ms": round(avg_latency),
    }


def filter_history(items: list[dict[str, Any]], query: str = "", session: str = "", backend: str = "") -> list[dict[str, Any]]:
    q = (query or "").strip().lower()
    s = (session or "").strip()
    b = (backend or "").strip()
    out = []
    for item in items:
        if s and str(item.get("session", "")) != s:
            continue
        if b and str(item.get("backend", "")) != b:
            continue
        if q:
            hay = " ".join(
                [
                    str(item.get("question", "")),
                    str(item.get("answer", "")),
                    str(item.get("model", "")),
                    str(item.get("session", "")),
                ]
            ).lower()
            if q not in hay:
                continue
        out.append(item)
    return out


def export_markdown(items: list[dict[str, Any]], title: str = "QuizRadar - Historique") -> str:
    summary = summarize_history(items)
    lines: list[str] = [
        f"# {title}",
        "",
        f"- Total : {summary['total']}",
        f"- Réponses en cache : {summary['cached']}",
        f"- Sessions : {summary['sessions']}",
        f"- Latence moyenne (ms) : {summary['avg_latency_ms']}",
        f"- Moteurs : {summary['backends']}",
        "",
    ]
    for idx, item in enumerate(items, start=1):
        ts = item.get("ts", "")
        q = str(item.get("question", "")).strip()
        a = str(item.get("answer", "")).strip()
        backend = item.get("backend", "")
        model = item.get("model", "")
        lines.append(f"## {idx}. {q[:120]}")
        if ts:
            lines.append(f"- Horodatage : `{ts}`")
        lines.append(f"- Moteur : `{backend}` `{model}`")
        if item.get("session"):
            lines.append(f"- Session : `{item.get('session')}`")
        lines.append("")
        lines.append("**Question**")
        lines.append("")
        lines.append(q)
        lines.append("")
        lines.append("**Réponse**")
        lines.append("")
        lines.append(a or "_(vide)_")
        lines.append("")
    return "\n".join(lines)


def export_csv(items: list[dict[str, Any]], output: str) -> None:
    fields = ["ts", "session", "backend", "model", "mode", "question", "answer", "cached", "latency_ms", "source"]
    with open(output, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for item in items:
            w.writerow({k: item.get(k, "") for k in fields})


def serve_history(path: str, host: str = "127.0.0.1", port: int = 8765) -> None:
    history_path = Path(path)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path not in ("/", "/index.html"):
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"Introuvable")
                return

            params = parse_qs(parsed.query)
            query = (params.get("q") or [""])[0]
            session = (params.get("session") or [""])[0]
            backend = (params.get("backend") or [""])[0]

            items = load_history(str(history_path))
            filtered = filter_history(items, query=query, session=session, backend=backend)
            summary = summarize_history(filtered)
            sessions = sorted({str(i.get("session", "")) for i in items if i.get("session")})
            backends = sorted({str(i.get("backend", "")) for i in items if i.get("backend")})

            rows = []
            for item in reversed(filtered[-300:]):
                q = escape(str(item.get("question", "")))
                a = escape(str(item.get("answer", ""))).replace("\n", "<br>")
                meta = escape(
                    f"{item.get('ts','')} | session={item.get('session','')} | {item.get('backend','')} | {item.get('model','')} | mode={item.get('mode','')} | cached={item.get('cached', False)} | {item.get('latency_ms', 0)}ms"
                )
                rows.append(
                    "<tr>"
                    f"<td><div class='meta'>{meta}</div><div class='q'>{q}</div></td>"
                    f"<td><div class='a'>{a}</div></td>"
                    "</tr>"
                )

            def opts(name: str, values: list[str], current: str) -> str:
                out = [f"<option value=''>Tous</option>"]
                for v in values:
                    sel = " selected" if v == current else ""
                    out.append(f"<option value='{escape(v)}'{sel}>{escape(v)}</option>")
                return "".join(out)

            html = f"""<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>QuizRadar Historique</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 24px; background: #0f1115; color: #e8e8e8; }}
    .card {{ background: #171a21; border: 1px solid #2a2f3a; border-radius: 10px; padding: 16px; margin-bottom: 16px; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ border-top: 1px solid #2a2f3a; padding: 12px; vertical-align: top; }}
    th {{ text-align: left; color: #9fb3c8; }}
    .meta {{ color: #9aa4b2; font-size: 12px; margin-bottom: 6px; }}
    .q {{ white-space: pre-wrap; }}
    .muted {{ color: #9aa4b2; }}
    input, select {{ background:#0f1115; color:#e8e8e8; border:1px solid #3a4150; border-radius:6px; padding:8px; }}
    button {{ background:#2b6cb0; color:white; border:0; border-radius:6px; padding:8px 12px; cursor:pointer; }}
    .filters {{ display:flex; gap:8px; flex-wrap:wrap; align-items:center; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>QuizRadar — Historique</h1>
    <p class="muted">Source : {escape(str(history_path))}</p>
    <p>Total : <strong>{summary['total']}</strong> | Cache : <strong>{summary['cached']}</strong> | Sessions : <strong>{summary['sessions']}</strong> | Latence moy. : <strong>{summary['avg_latency_ms']} ms</strong> | Moteurs : <strong>{escape(str(summary['backends']))}</strong></p>
    <form class="filters" method="get">
      <input type="text" name="q" placeholder="Rechercher..." value="{escape(query)}" />
      <select name="session">{opts('session', sessions, session)}</select>
      <select name="backend">{opts('backend', backends, backend)}</select>
      <button type="submit">Filtrer</button>
      <a class="muted" href="/">Réinitialiser</a>
    </form>
  </div>
  <div class="card">
    <table>
      <thead><tr><th>Question</th><th>Réponse</th></tr></thead>
      <tbody>
        {''.join(rows) if rows else '<tr><td colspan="2" class="muted">Aucune entrée.</td></tr>'}
      </tbody>
    </table>
  </div>
</body>
</html>"""
            data = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            return

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Tableau de bord QuizRadar : http://{host}:{port} (source : {history_path})")
    print("Ctrl+C pour arrêter.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
