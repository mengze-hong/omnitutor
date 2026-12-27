#!/usr/bin/env python3
"""Tiny /transcribe -> SenseVoice /sessions/{sid} HTTP bridge on 127.0.0.1:28219."""
import json, urllib.request, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UP = "http://127.0.0.1:28212"
SIL_PAD = bytes(int(16000 * 1.2) * 2)  # 1.2s silence tail to flush official_vad_end

def _post(path, body, raw=False):
    data = body if raw else json.dumps(body).encode()
    hdr = {"Content-Type": "application/octet-stream" if raw else "application/json"}
    req = urllib.request.Request(f"{UP}{path}", data=data, headers=hdr, method="POST")
    with urllib.request.urlopen(req, timeout=20.0) as r:
        return json.loads(r.read().decode("utf-8"))

def _extract(res):
    if not isinstance(res, dict):
        return ""
    tr = res.get("transcript")
    if isinstance(tr, dict) and tr.get("text"):
        return str(tr["text"]).strip()
    if isinstance(tr, str) and tr.strip():
        return tr.strip()
    if res.get("text"):
        return str(res["text"]).strip()
    return ""

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"{\"ok\":true}")
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        pcm = self.rfile.read(n) + SIL_PAD
        sid = uuid.uuid4().hex[:12]
        _post(f"/sessions/{sid}", {})
        texts = []
        step = 32000
        for off in range(0, len(pcm), step):
            t = _extract(_post(f"/sessions/{sid}/pcm", pcm[off:off+step], raw=True))
            if t: texts.append(t)
        t_end = _extract(_post(f"/sessions/{sid}/end", {}))
        if t_end: texts.append(t_end)
        seen, out = set(), []
        for t in texts:
            if t not in seen: seen.add(t); out.append(t)
        resp = json.dumps({"text": " ".join(out).strip()}, ensure_ascii=False).encode("utf-8")
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(resp)

ThreadingHTTPServer(("127.0.0.1", 28219), H).serve_forever()
