"""Mock ComfyUI (port 18188) and mock OpenAI-compatible LLM (port 18000) for testing h3_loop.py.

ComfyUI mock: accepts /prompt, reports the job as queued once and then finished with a SaveVideo-style
output ({"images": [...], "animated": [true]}), serves reference images and the render through /view.
Every posted workflow is saved to out/posted_N.json. LLM mock: answers draft, judge and revise calls
with well-formed replies, records each call to out/llm.jsonl.
"""
import json
import re
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

HERE = Path(__file__).parent
ASSETS, OUT = HERE / "assets", HERE / "out"
API_KEY = "test-key"
jobs, posted, lock = {}, [], threading.Lock()
calls = {"n": 0}


class Comfy(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        wf = data["prompt"]
        for nid, n in wf.items():  # ComfyUI rejects nodes without a class_type
            if "class_type" not in n:
                return self.send_json({"error": f"node {nid} has no class_type"}, 400)
            for v in n["inputs"].values():  # every link must point at an existing node
                if isinstance(v, list) and len(v) == 2 and str(v[0]) not in wf:
                    return self.send_json({"error": f"node {nid} links to missing node {v[0]}"}, 400)
        pid = uuid.uuid4().hex
        with lock:
            posted.append(wf)
            (OUT / f"posted_{len(posted)}.json").write_text(json.dumps(wf, indent=1))
            jobs[pid] = 0
        self.send_json({"prompt_id": pid, "number": len(posted)})

    def do_GET(self):
        u = urlparse(self.path)
        if u.path.startswith("/history/"):
            pid = u.path.rsplit("/", 1)[1]
            with lock:
                if pid not in jobs:
                    return self.send_json({})
                jobs[pid] += 1
                if jobs[pid] < 2:  # first poll: still queued
                    return self.send_json({})
            out = {"92": {"images": [{"filename": f"MiniMax_H3_{pid[:6]}_.mp4", "subfolder": "video",
                                      "type": "output"}], "animated": [True]}}
            return self.send_json({pid: {"outputs": out, "status": {"status_str": "success", "completed": True}}})
        if u.path == "/view":
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if q.get("type") == "input":
                f = ASSETS / q["filename"]
            elif q["filename"].endswith(".mp4"):
                f = ASSETS / "render.mp4"
            else:
                f = None
            if not f or not f.is_file():
                self.send_response(404)
                self.end_headers()
                return
            body = f.read_bytes()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()


REF_PROMPT = """subject_definitions:
<Subject 1>: The boy from <Picture 1>, about eight, red cape, freckles.
<Subject 2>: The mecha dragon from <Picture 2>, blue-black armour plates, glowing eyes.

summary:
[reference generation] <Subject 1> taunts <Subject 2> on a rooftop at night.

retention_analysis:
<Subject 1>: fully_preserved. look kept in all shots.
<Subject 2>: fully_preserved. look kept in all shots.

detailed_description:
Bold comic-book ink style. [Shot 1] Wide shot, <Subject 1> (the freckled boy in the red cape) stands facing right toward <Subject 2> (the blue-black mecha dragon), who faces left. [Shot 2] At 00:02.500, the camera cuts to a close-up of <Subject 2> roaring.

overall_soundscape:
Wind across the rooftop, distant traffic.

non_diegetic_music:
Brassy heroic stinger."""

BASE_PROMPT = """integrated_multimodal_description:
[Shot 1] Realistic cinematic look, a flying car weaves between towers at dusk, camera tracking alongside.

overall_soundscape:
Engine whine, rain hiss.

non_diegetic_music:
N/A"""


def texts(content):
    return "\n".join(p.get("text", "") for p in content if p.get("type") == "text") if isinstance(content, list) else content


class LLM(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.endswith("/models"):
            return Comfy.send_json(self, {"data": [{"id": "mock-model"}]})

    def do_POST(self):
        if self.headers.get("Authorization") != f"Bearer {API_KEY}":
            return Comfy.send_json(self, {"error": "unauthorized"}, 401)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        system, user = body["messages"][0]["content"], body["messages"][1]["content"]
        utext = texts(user)
        n_images = sum(1 for p in user if isinstance(p, dict) and p.get("type") == "image_url")
        with lock:
            calls["n"] += 1
            n = calls["n"]
        ref = "reference-to-video" in system
        if "strict reviewer" in system:
            kind = "judge"
            keys = re.findall(r'"([a-z_]+)": 0', utext.split("SCORES:")[-1])
            score = 5 + (n % 4)
            reply = ("SCORES: {" + ", ".join(f'"{k}": {score}' for k in keys) + "}\nPROBLEMS:\n- at 1.50s the boy faces the camera\n"
                     "GOOD:\n- strong ink style")
        elif "Rewrite the BEST PROMPT" in utext:
            kind = "revise"
            reply = "CHANGES:\n- turned the boy to face the dragon\n===PROMPT===\n" + (REF_PROMPT if ref else BASE_PROMPT) + "\n===END==="
        else:
            kind = "draft"
            reply = REF_PROMPT if ref else BASE_PROMPT
        rec = {"n": n, "kind": kind, "images": n_images, "thinking": body.get("chat_template_kwargs"),
               "picture_labels": re.findall(r"Reference image \d+ = <Picture \d+> \([^)]*\)", utext),
               "duration_lock": (re.findall(r"DURATION LOCK: [^.]*\.\d+ seconds", utext) or [None])[0]}
        with open(OUT / "llm.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        Comfy.send_json(self, {"choices": [{"message": {"content": reply}, "finish_reason": "stop"}],
                               "usage": {"total_tokens": 1}})


if __name__ == "__main__":
    servers = [ThreadingHTTPServer(("127.0.0.1", 18188), Comfy), ThreadingHTTPServer(("127.0.0.1", 18000), LLM)]
    for s in servers:
        threading.Thread(target=s.serve_forever, daemon=True).start()
    print("mocks up", flush=True)
    threading.Event().wait()
