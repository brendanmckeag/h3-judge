#!/usr/bin/env python3
"""
h3_loop.py - prompt self-improvement loop for MiniMax H3 in ComfyUI.

Works with ComfyUI's own MiniMax H3 templates (reference-to-video or text-to-video, no custom nodes)
and with the DaSiWa MiniMaxH3Director workflow; it detects which one the API export contains.
ComfyUI can be local or on a pod: the script only needs its address (--comfy).

Each iteration:
  1. a remote vision LLM (OpenAI-compatible endpoint, e.g. vLLM on Runpod) writes an H3 prompt
  2. the prompt and seed are written into a copy of the workflow and queued on ComfyUI
  3. the finished video is downloaded and sampled into frames with ffmpeg
  4. the LLM scores the frames against your goal, then rewrites the best prompt so far

Needs: Python 3.9+, ffmpeg/ffprobe on PATH, no pip packages.

Example:
  python h3_loop.py --workflow h3_api.json --goal "comic-book showdown: kid taunts the dragon" ^
      --llm-base http://127.0.0.1:8000/v1 --model Qwen/Qwen3.8-Flash-Next --iters 6
"""
import argparse
import ast
import base64
import json
import math
import operator
import os
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

REF_LABELS = ["subject_definitions", "summary", "retention_analysis",
              "detailed_description", "overall_soundscape", "non_diegetic_music"]
BASE_LABELS = ["integrated_multimodal_description", "overall_soundscape", "non_diegetic_music"]
SCORE_KEYS = {"goal_match": 3, "reference_fidelity": 2, "motion": 2, "artifacts": 2, "composition": 1}

# ----------------------------------------------------------------------------- prompts

REF_FORMAT = """You write prompts for MiniMax H3 reference-to-video (REF2VA). H3 was trained on one strict caption format. Follow it exactly.

Six sections, in this order, each starting with its label and a colon, all prose in English:

subject_definitions:
One line per subject: `<Subject N>: The ... from <Picture K>, ...`. Name the source picture and describe the full look item by item (age range, build, face, hair, every garment with its colour, marks; for objects material, colour, scale). Describe only what is actually visible in the reference pictures you were shown. <Picture K> is the K-th reference image in the order given.

summary:
One short paragraph starting with a bracketed task type, normally `[reference generation]`. Use only labels already defined.

retention_analysis:
One line per label: `<Subject N>: marker. what is kept, what changes, which shots.` Markers: fully_preserved, partially_preserved, attribute_transfer, weak_reference. A new action or background is not a loss of fidelity; a change of medium or look is partially_preserved.

detailed_description:
One or two sentences of overall visual style, then numbered shots. `[Shot 1]` has no timestamp. Later shots start `[Shot 2] At 00:SS.mmm, the camera cuts to ...` with one cut time each, strictly increasing. Each shot is a moment-to-moment playback description: framing, who is where and facing which way, environment and light, actions in order, camera movement with type/amount/speed, and the sounds in that shot. Every time a subject appears, restate enough of its look to identify it; a bare label draws nothing. State body orientation and gaze direction explicitly, because the model defaults to subjects facing the viewer. Spoken words go inside `<d>[English] words.</d>` with the speaker written like `<Subject 1> (S1)` outside the tag; on-screen text goes in double quotes.

overall_soundscape:
1-4 sentences of ambience and physical sound. No dialogue.

non_diegetic_music:
1-3 sentences of score, or N/A.

Rules:
- No negative phrasing and no lists of unwanted things: describe what should be there instead.
- Never invent a label that is not defined in subject_definitions.
- Do not describe more events than fit: about one clear action beat per two to three seconds.
- Output the prompt only. No commentary, no markdown fences."""

BASE_FORMAT = """You write prompts for MiniMax H3 text-to-video (T2VA). H3 was trained on one strict caption format. Follow it exactly.

Three sections, in this order, each starting with its label and a colon, all prose in English:

integrated_multimodal_description:
Numbered shots. `[Shot 1]` has no timestamp. Later shots start `[Shot 2] At 00:SS.mmm ...` with strictly increasing cut times. Each shot is a moment-to-moment playback description: style and look, framing, subjects with full appearance, orientation and gaze, environment and light, actions in order, camera movement, and sounds. Spoken words go inside `<d>[English] words.</d>`; on-screen text goes in double quotes.

overall_soundscape:
1-4 sentences of ambience and physical sound. No dialogue.

non_diegetic_music:
1-3 sentences of score, or N/A.

Rules:
- No negative phrasing: describe what should be there instead.
- About one clear action beat per two to three seconds.
- Output the prompt only. No commentary, no markdown fences."""

JUDGE_SYSTEM = """You are a strict reviewer of AI-generated video. You are shown the goal, the prompt that was used, any reference pictures, and frames sampled in time order from the result. You cannot hear the audio, so do not score it.

Score each of these from 1 to 10 using the whole range (5 = mediocre, 8 = good, 10 = flawless):
- goal_match: does the video show what the goal asks for, including mood and action?
- reference_fidelity: do subjects match the reference pictures (identity, outfit, colours, style)? Use 5 if there are no references.
- motion: judging from how the frames change, is there clear, plausible, purposeful movement rather than a near-static or looping clip?
- artifacts: freedom from defects (melted hands or faces, extra limbs, flicker, garbled text, morphing). 10 = clean.
- composition: framing, lighting, readability.
@@TARGET_RULE@@
Answer in exactly this layout and nothing else:
SCORES: {@@SCORE_EXAMPLE@@}
PROBLEMS:
- most important concrete problem, naming the frame time where it is visible
- next problem
GOOD:
- what is working and must be kept"""

TARGET_RULE = """- vs_target: compare the result with the TARGET VIDEO frames, on the qualities the target is good at (energy and clarity of motion, staging, camera work, polish). 5 = on par with the target, below 5 = the target is better, above 5 = the result beats it. The result is meant to use different subjects, so never mark it down for that. In PROBLEMS, say specifically what the target still does better.
"""
TARGET_WEIGHT = 3
ESCALATE_RULE = """- escalation: how far the result goes on this axis: {axis}. 1 = tame, 5 = moderate, 10 = as extreme as a clip this length could show. Score only what is visible in the frames, not what the prompt claims. In PROBLEMS, name the moments that are still tame.
"""
ESCALATE_WEIGHT = 3
ESCALATE_AXIS = ""


def judge_system():
    example = ", ".join(f'"{k}": 0' for k in SCORE_KEYS)
    rule = TARGET_RULE if "vs_target" in SCORE_KEYS else ""
    if "escalation" in SCORE_KEYS:
        rule += ESCALATE_RULE.format(axis=ESCALATE_AXIS)
    return JUDGE_SYSTEM.replace("@@TARGET_RULE@@", rule).replace("@@SCORE_EXAMPLE@@", example)


REVISE_INSTRUCTIONS = """Rewrite the BEST PROMPT below to fix its listed problems while keeping what works.
- Change the wording that plausibly caused each problem; do not rewrite parts that are working.
- Fix problems by describing the desired result more concretely, never by adding "no ..." or "avoid ...".
- If an earlier attempt already tried a change and scored lower, do something different.
- Keep the goal and mood. Keep every reference label and its numbering.

Answer in exactly this layout:
CHANGES:
- one line per change and why
===PROMPT===
the complete new prompt
===END==="""

# ----------------------------------------------------------------------------- small helpers


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def http_json(url, payload=None, headers=None, timeout=60):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {e.code} from {url}\n{body[:3000]}") from None


def http_bytes(url, timeout=300):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {p.stderr.strip()[-800:]}")
    return p.stdout


def to_jpeg(src, dst, max_side, seek=None):
    """Still or video frame -> downscaled JPEG via ffmpeg."""
    dst = Path(dst)
    dst.unlink(missing_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    if seek is not None:
        cmd += ["-ss", f"{seek:.3f}"]
    scale = f"scale='if(gt(iw,ih),min({max_side},iw),-2)':'if(gt(iw,ih),-2,min({max_side},ih))'"
    # Force full-range 8-bit 4:2:0: newer ffmpeg refuses to open the JPEG encoder for
    # limited-range, 10-bit/HDR or 4:4:4 sources otherwise.
    vf = scale + ":out_range=pc,format=yuvj420p"
    cmd += ["-i", str(src), "-frames:v", "1", "-vf", vf, "-strict", "unofficial", "-q:v", "3", str(dst)]
    run(cmd)
    if not dst.is_file() or dst.stat().st_size == 0:
        # ffmpeg exits cleanly but writes nothing when the seek lands past the last video frame
        raise LookupError(f"no frame at {seek}s in {src}")
    return dst


def data_url(path):
    return "data:image/jpeg;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def img_part(path):
    return {"type": "image_url", "image_url": {"url": data_url(path)}}


def txt_part(text):
    return {"type": "text", "text": text}


def sample_frames(video, out_dir, prefix, n, size, label):
    """Evenly spaced frames from a video -> (chat parts, duration in seconds)."""
    def probe(entries, extra=()):
        out = run(["ffprobe", "-v", "error", *extra, "-show_entries", entries, "-of", "csv=p=0", str(video)])
        try:
            return float(out.strip().splitlines()[0].strip(","))
        except (ValueError, IndexError):
            return None
    # The file can run longer than its picture track (longer audio, padding), so prefer the video stream's length.
    vdur = probe("stream=duration", ("-select_streams", "v:0"))
    if not vdur:
        # WebM/MKV often store no per-stream length: take the last video packet's timestamp instead.
        out = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                   "-of", "csv=p=0", str(video)])
        stamps = [float(x.strip(",")) for x in out.split() if x.strip(",").replace(".", "", 1).isdigit()]
        vdur = max(stamps) if stamps else None
    durs = [d for d in (vdur, probe("format=duration")) if d and d > 0]
    if not durs:
        raise RuntimeError(f"could not read the duration of {video}")
    dur = min(durs)
    parts = []
    for k in range(n):
        t = dur * (k + 0.5) / n
        for back in (0, 0.2, 0.5, 1.0, 2.0):
            tt = max(t - back, 0)
            try:
                jpg = to_jpeg(video, Path(out_dir) / f"{prefix}_{k + 1:02d}_{tt:05.2f}s.jpg", size, seek=tt)
            except LookupError:
                continue
            parts += [txt_part(f"{label} at {tt:.2f}s:"), img_part(jpg)]
            break
        else:
            log(f"  skipped a frame near {t:.2f}s of {Path(video).name}: nothing decodable there")
    if not parts:
        raise RuntimeError(f"could not extract any frames from {video}")
    return parts, dur


def snapped_frames(seconds):
    n = max(5, math.floor(float(seconds) * 24 + 0.5))
    while n % 17 != 5:
        n += 1
    return n

# ----------------------------------------------------------------------------- workflow handling


# Built-in ComfyUI H3 conditioning nodes (the official templates use these, no custom nodes needed).
BUILTIN_H3 = ("MiniMaxH3ReferenceToVideo", "MiniMaxH3ImageToVideo")
# Seed inputs the loop sets each round.
SEED_INPUTS = {"RandomNoise": "noise_seed", "KSampler": "seed", "KSamplerAdvanced": "noise_seed",
               "DaSiWa_SeedControl": "seed"}
LOAD_IMAGE_NODES = ("LoadImage", "LoadImageOutput")
MATH_FUNCS = {"min": min, "max": max, "abs": abs, "round": round, "int": int, "float": float,
              "floor": math.floor, "ceil": math.ceil}
MATH_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
            ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}


def nodes_of(wf, class_type):
    return [(nid, n) for nid, n in wf.items() if isinstance(n, dict) and n.get("class_type") == class_type]


def find_node(wf, class_type):
    hits = nodes_of(wf, class_type)
    if len(hits) != 1:
        raise SystemExit(f"Expected exactly one {class_type} node in the API workflow, found {len(hits)}.")
    return hits[0]


def is_link(v):
    """In an API export a linked input is [source node id, output index]."""
    return isinstance(v, list) and len(v) == 2 and isinstance(v[0], (str, int)) and isinstance(v[1], int)


def load_workflow(path):
    wf = json.loads(Path(path).read_text(encoding="utf-8"))
    if "nodes" in wf and "links" in wf:
        raise SystemExit(
            "This is the normal (UI) workflow save. The loop needs the API export:\n"
            "  ComfyUI menu -> Workflow -> Export (API), with your references already loaded.")
    return wf


def eval_math(expr, names):
    """Evaluate a ComfyMathExpression for plain arithmetic, as the node would. None if it can't."""
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.Name) and n.id in names:
            return names[n.id]
        if isinstance(n, ast.BinOp) and type(n.op) in MATH_OPS:
            return MATH_OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in MATH_FUNCS and not n.keywords:
            return MATH_FUNCS[n.func.id](*[ev(a) for a in n.args])
        raise ValueError(ast.dump(n))
    try:
        return ev(ast.parse(str(expr), mode="eval"))
    except (ValueError, SyntaxError, TypeError, ZeroDivisionError):
        return None


def resolve_number(wf, v, depth=8):
    """A literal number, or the number behind a link through primitive and math-expression nodes."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return v
    if not is_link(v) or depth == 0:
        return None
    n = wf.get(str(v[0])) or {}
    inp = n.get("inputs", {})
    if n.get("class_type") == "ComfyMathExpression":
        names = {}
        for k, val in inp.items():
            if k.startswith("values."):
                x = resolve_number(wf, val, depth - 1)
                if x is None:
                    return None
                names[k.split(".", 1)[1]] = x
        return eval_math(inp.get("expression", ""), names)
    if "value" in inp:  # PrimitiveInt, PrimitiveFloat and similar
        return resolve_number(wf, inp["value"], depth - 1)
    return None


def trace_image_file(wf, ref, depth=6):
    """Follow a reference input upstream to its Load Image node and return the file it loads."""
    queue, seen = [ref], set()
    while queue and depth:
        nxt = []
        for r in queue:
            if not is_link(r) or str(r[0]) in seen:
                continue
            seen.add(str(r[0]))
            n = wf.get(str(r[0])) or {}
            inp = n.get("inputs", {})
            if n.get("class_type") in LOAD_IMAGE_NODES and isinstance(inp.get("image"), str):
                return inp["image"]
            nxt += [v for v in inp.values() if is_link(v)]
        queue, depth = nxt, depth - 1
    return None


def seed_targets(wf):
    """(node id, input name) pairs that get the round's seed. Seeds wired from other logic are left alone."""
    out = []
    for nid, n in wf.items():
        key = SEED_INPUTS.get(n.get("class_type")) if isinstance(n, dict) else None
        if not key:
            continue
        v = n.get("inputs", {}).get(key)
        src = (wf.get(str(v[0])) or {}).get("class_type", "") if is_link(v) else ""
        if n["class_type"] == "DaSiWa_SeedControl" or not is_link(v) or src.startswith("Primitive"):
            out.append((nid, key))
    return out


def director_info(wf):
    nid, d = find_node(wf, "MiniMaxH3Director")
    inp = d["inputs"]
    mode = inp.get("mode")
    if mode not in ("REF2VA", "T2VA"):
        raise SystemExit(f"Director mode is {mode}. This script handles REF2VA and T2VA.")
    try:
        state = json.loads(inp.get("timeline_data") or "{}")
    except json.JSONDecodeError:
        state = {}
    if (state.get("continuity") or {}).get("operation") == "continue":
        raise SystemExit("Continuity is set to 'continue' in the Director; it ignores an external prompt. "
                         "Set it to a new take and re-export.")
    items = [i for i in state.get("items", []) if isinstance(i, dict)]
    by_type = {"image": [], "video": [], "audio": []}
    for idx, it in enumerate(items):
        if it.get("type") in by_type and isinstance(it.get("value"), str):
            by_type[it["type"]].append((it.get("slot", idx), idx, it["value"]))
    refs = {k: [v for _, _, v in sorted(vals)] for k, vals in by_type.items()}
    return {"kind": "director", "label": "DaSiWa MiniMaxH3Director", "node": nid, "mode": mode,
            "frames": snapped_frames(float(inp.get("duration", 5))), "refs": refs, "set_length": False}


def builtin_info(wf, duration):
    hits = [h for ct in BUILTIN_H3 for h in nodes_of(wf, ct)]
    if len(hits) != 1:
        raise SystemExit(
            f"Found {len(hits)} MiniMax H3 conditioning nodes; the loop needs exactly one. Use ComfyUI's "
            "'MiniMax H3 Reference to Video' or text-to-video template, or a DaSiWa MiniMaxH3Director workflow.")
    nid, node = hits[0]
    inp = node["inputs"]
    if node["class_type"] == "MiniMaxH3ImageToVideo":
        if "first_frame" in inp or "last_frame" in inp:
            raise SystemExit("A first or last frame is connected, so this is image-to-video. "
                             "The script handles reference-to-video and text-to-video only.")
        mode = "T2VA"
    else:
        mode = "REF2VA"

    refs = {"image": [], "video": [], "audio": []}
    slots = []
    for key, v in inp.items():
        m = re.search(r"ref_(video_audio|image|video|audio)_(\d+)$", key)
        if m and is_link(v):
            slots.append((m.group(1), int(m.group(2)), v))
    for kind, n, v in sorted(slots, key=lambda s: s[1]):
        if kind == "image":
            f = trace_image_file(wf, v)
            if f is None:
                raise SystemExit(f"Reference image slot {n + 1} is not fed by a Load Image node, so the LLM can't "
                                 "be shown it. Connect a Load Image node to that slot and re-export.")
            refs["image"].append(f)
        else:  # videos and audio are counted; the LLM is told about them but can't see them
            refs["audio" if "audio" in kind else "video"].append(f"slot {n + 1}")

    if duration:
        frames, set_length = snapped_frames(duration), True
    else:
        length = resolve_number(wf, inp.get("length"))
        if length is None:
            raise SystemExit("Could not work out the clip length from the workflow. Pass --duration with the "
                             "length in seconds; the script then writes it into the workflow as well.")
        frames, set_length = snapped_frames(int(length) / 24), False
    label = "ComfyUI built-in " + ("MiniMax H3 Reference to Video" if mode == "REF2VA" else "MiniMax H3 text-to-video")
    return {"kind": "builtin", "label": label, "node": nid, "mode": mode, "frames": frames, "refs": refs,
            "set_length": set_length}


def inspect_workflow(wf, duration=None):
    """Work out what the exported workflow renders and where the loop writes into it."""
    if nodes_of(wf, "MiniMaxH3Director"):
        if duration:
            raise SystemExit("--duration is for the built-in H3 template. Set the duration in the Director instead.")
        info = director_info(wf)
    else:
        info = builtin_info(wf, duration)
    info["seeds"] = seed_targets(wf)
    return info


def patch_workflow(wf, info, prompt, seed):
    wf = json.loads(json.dumps(wf))
    node = wf[info["node"]]
    if info["kind"] == "director":
        node["inputs"]["external_prompt_overwrite"] = prompt
    else:
        node["inputs"]["prompt"] = prompt  # a literal replaces the link from the prompt text box
        if info["set_length"]:
            node["inputs"]["length"] = info["frames"]
    for nid, key in info["seeds"]:
        wf[nid]["inputs"][key] = int(seed)
    return wf

# ----------------------------------------------------------------------------- ComfyUI


class Comfy:
    def __init__(self, base):
        self.base = base.rstrip("/")
        self.client_id = uuid.uuid4().hex

    def view_url(self, filename, subfolder="", type_="output"):
        q = urllib.parse.urlencode({"filename": filename, "subfolder": subfolder, "type": type_})
        return f"{self.base}/view?{q}"

    def fetch_input(self, value, dst):
        value = value.replace("\\", "/")
        sub, _, name = value.rpartition("/")
        m = re.match(r"^(.*) \[(input|output|temp)\]$", name)
        type_ = "input"
        if m:
            name, type_ = m.group(1), m.group(2)
        Path(dst).write_bytes(http_bytes(self.view_url(name, sub, type_)))
        return dst

    def generate(self, wf, timeout):
        res = http_json(f"{self.base}/prompt", {"prompt": wf, "client_id": self.client_id})
        pid = res["prompt_id"]
        t0 = time.time()
        while time.time() - t0 < timeout:
            time.sleep(3)
            hist = http_json(f"{self.base}/history/{pid}").get(pid)
            if not hist:
                continue
            status = hist.get("status", {})
            if status.get("status_str") == "error":
                errs = [m[1] for m in status.get("messages", []) if m and m[0] == "execution_error"]
                detail = errs[0] if errs else status
                raise RuntimeError("ComfyUI execution error: " + json.dumps(detail)[:2000])
            if status.get("completed") or hist.get("outputs"):
                vids = []
                for out in hist.get("outputs", {}).values():
                    for key in ("gifs", "videos", "images"):
                        for a in out.get(key, []) or []:
                            if str(a.get("filename", "")).lower().endswith((".webm", ".mkv", ".mp4", ".mov")):
                                vids.append(a)
                if not vids:
                    raise RuntimeError("Run finished but no video was reported. Is the video Combine node saving output?")
                return vids[-1]
        raise TimeoutError(f"ComfyUI did not finish within {timeout}s")

# ----------------------------------------------------------------------------- LLM


class LLM:
    def __init__(self, base, model, key, max_tokens, think):
        self.url = base.rstrip("/") + "/chat/completions"
        self.model, self.key, self.max_tokens, self.think = model, key, max_tokens, think

    def chat(self, system, content, temperature):
        body = {"model": self.model, "temperature": temperature, "max_tokens": self.max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
        if self.think == "off":
            body["chat_template_kwargs"] = {"enable_thinking": False}
        else:
            body["chat_template_kwargs"] = {"enable_thinking": True}
            body["reasoning_effort"] = self.think
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        last = None
        for attempt in range(3):
            try:
                res = http_json(self.url, body, headers, timeout=600)
                text = res["choices"][0]["message"].get("content") or ""
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
                if text:
                    return text
                choice = res["choices"][0]
                msg = choice["message"]
                thought = msg.get("reasoning_content") or msg.get("reasoning") or ""
                last = RuntimeError(
                    f"empty reply (finish_reason={choice.get('finish_reason')}, reasoning text={len(thought)} chars, "
                    f"usage={res.get('usage')}). "
                    + ("Thinking was requested off but the server reasoned anyway: it is ignoring "
                       "chat_template_kwargs. Check how the model is served, or raise --max-tokens."
                       if self.think == "off" and thought else
                       "Reasoning used the whole budget: use --think off or raise --max-tokens."))
            except (RuntimeError, urllib.error.URLError, TimeoutError, KeyError) as e:
                last = e
            time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"LLM call failed: {last}")

# ----------------------------------------------------------------------------- prompt checks / parsing


def clean_prompt(text):
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z]*\s*\n", "", text)
    text = re.sub(r"\n```\s*$", "", text)
    return text.strip()


def validate_prompt(text, labels, real_seconds):
    issues = []
    pos = -1
    for lab in labels:
        m = re.search(rf"^{lab}:", text, flags=re.M)
        if not m:
            issues.append(f"missing section label '{lab}:' at the start of a line")
        elif m.start() < pos:
            issues.append(f"section '{lab}:' is out of order")
        else:
            pos = m.start()
    stamps = [int(a) * 60 + float(b) for a, b in re.findall(r"At (\d\d):(\d\d\.\d{3})", text)]
    limit = real_seconds - 1.0
    for s in stamps:
        if s >= limit:
            issues.append(f"cut at {s:.3f}s is too late for a {real_seconds:.2f}s clip (latest allowed {limit:.3f}s)")
    if stamps != sorted(stamps):
        issues.append("cut timestamps are not increasing")
    if "subject_definitions" in labels:
        defined = set(re.findall(r"^<(Subject \d+)>:", text.split("summary:")[0], flags=re.M))
        used = set(re.findall(r"<(Subject \d+)>", text))
        if used - defined:
            issues.append("labels used but not defined: " + ", ".join(sorted(used - defined)))
    return issues


def parse_judge(text):
    m = re.search(r"SCORES:\s*(\{.*?\})", text, flags=re.S)
    if not m:
        raise ValueError("no SCORES line")
    raw = {str(k).strip().lower(): v for k, v in json.loads(m.group(1)).items()}
    scores = {}
    for k in SCORE_KEYS:
        try:
            scores[k] = max(1.0, min(10.0, float(raw[k])))
        except (KeyError, TypeError, ValueError):
            pass
    missing = [k for k in SCORE_KEYS if k not in scores]
    if len(scores) < 3:
        raise ValueError("fewer than three usable scores")

    def block(name):
        b = re.search(rf"{name}:\s*\n(.*?)(?=\n[A-Z]+:|\Z)", text, flags=re.S)
        return [ln.strip(" -\t") for ln in b.group(1).splitlines() if ln.strip(" -\t")] if b else []
    total = sum(scores[k] * SCORE_KEYS[k] for k in scores) / sum(SCORE_KEYS[k] for k in scores)
    return {"scores": scores, "total": round(total, 2), "problems": block("PROBLEMS"), "good": block("GOOD"),
            "missing": missing}


def parse_revision(text):
    m = re.search(r"===PROMPT===\s*(.*?)\s*(?:===END===|\Z)", text, flags=re.S)
    if not m:
        raise ValueError("no ===PROMPT=== block")
    c = re.search(r"CHANGES:\s*\n(.*?)(?====PROMPT===)", text, flags=re.S)
    changes = [ln.strip(" -\t") for ln in c.group(1).splitlines() if ln.strip(" -\t")] if c else []
    return clean_prompt(m.group(1)), changes

# ----------------------------------------------------------------------------- main loop


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workflow", required=True, help="API-format export of the H3 workflow")
    ap.add_argument("--goal", required=True, help="what the video should show; text, or @file.txt")
    ap.add_argument("--llm-base", required=True, help="OpenAI-compatible base URL ending in /v1")
    ap.add_argument("--model", required=True, help="model name as the server lists it")
    ap.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", ""), help="or set LLM_API_KEY")
    ap.add_argument("--comfy", default="http://127.0.0.1:8188")
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--target", type=float, default=9.0, help="stop early at this weighted score")
    ap.add_argument("--seed", type=int, default=None, help="fixed seed (default: one random seed reused every round)")
    ap.add_argument("--random-seed", action="store_true", help="new seed every round (noisier comparison)")
    ap.add_argument("--frames", type=int, default=8, help="frames shown to the judge")
    ap.add_argument("--frame-size", type=int, default=768)
    ap.add_argument("--ref-note", default="", help="describe video/audio references the LLM cannot see")
    ap.add_argument("--target-video", default=None,
                    help="a video to take inspiration from and try to beat (the LLM sees its frames; H3 does not)")
    ap.add_argument("--escalate", default=None, metavar="AXIS",
                    help='push further every round on this axis, e.g. "ferocity of the fight"')
    ap.add_argument("--start-prompt", default=None, help="@file with a prompt to start from instead of a fresh draft")
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--think", choices=["off", "low", "medium", "xhigh"], default="off",
                    help="model reasoning; off is fastest and is the default")
    ap.add_argument("--gen-timeout", type=int, default=3600)
    ap.add_argument("--duration", type=float, default=None,
                    help="clip length in seconds, for a built-in template whose length the script can't read; "
                         "it is also written into the workflow")
    ap.add_argument("--out", default="h3_runs")
    args = ap.parse_args()

    def read_arg(v):
        return Path(v[1:]).read_text(encoding="utf-8").strip() if v and v.startswith("@") else v
    goal = read_arg(args.goal)

    wf = load_workflow(args.workflow)
    info = inspect_workflow(wf, args.duration)
    mode, refs, frames_n = info["mode"], info["refs"], info["frames"]
    labels = REF_LABELS if mode == "REF2VA" else BASE_LABELS
    fmt = REF_FORMAT if mode == "REF2VA" else BASE_FORMAT
    real_s = frames_n / 24
    budget = round(real_s * 45)

    comfy = Comfy(args.comfy)
    llm = LLM(args.llm_base, args.model, args.api_key, args.max_tokens, args.think)
    run_dir = Path(args.out) / time.strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True)
    log(f"Run folder: {run_dir.resolve()}")
    log(f"Workflow: {info['label']}")
    log(f"Mode {mode}, {frames_n} frames = {real_s:.2f}s" + (" (set by --duration)" if info["set_length"] else "")
        + f", references: {len(refs['image'])} image, {len(refs['video'])} video, {len(refs['audio'])} audio")
    if info["seeds"]:
        log("Seed is set each round on: " + ", ".join(f"{wf[n]['class_type']}.{k}" for n, k in info["seeds"]))
    else:
        log("WARNING: no seed input found (RandomNoise, KSampler or DaSiWa_SeedControl), so the seed is not "
            "controlled and rounds will differ by noise as well as by prompt.")
    if mode == "REF2VA" and not any(refs.values()):
        log("WARNING: no references found in the exported workflow. Load them and re-export.")

    # reference pictures the LLM can look at
    ref_parts = []
    for i, value in enumerate(refs["image"] if mode == "REF2VA" else [], 1):
        raw = comfy.fetch_input(value, run_dir / f"ref_raw_{i}{Path(value.split(' [')[0]).suffix or '.png'}")
        jpg = to_jpeg(raw, run_dir / f"ref_{i}.jpg", args.frame_size)
        ref_parts += [txt_part(f"Reference image {i} = <Picture {i}> ({value}):"), img_part(jpg)]
        log(f"  <Picture {i}> = {value}")

    global ESCALATE_AXIS
    if args.escalate:
        ESCALATE_AXIS = read_arg(args.escalate)
        SCORE_KEYS["escalation"] = ESCALATE_WEIGHT
        log(f"Escalating each round on: {ESCALATE_AXIS}")
    target_parts, target_writer = [], ""
    if args.target_video:
        if not Path(args.target_video).is_file():
            raise SystemExit(f"Target video not found: {args.target_video}")
        frames, tdur = sample_frames(args.target_video, run_dir, "target", args.frames, args.frame_size, "TARGET VIDEO frame")
        target_parts = [txt_part(f"TARGET VIDEO ({tdur:.2f}s), {args.frames} frames in time order:")] + frames
        SCORE_KEYS["vs_target"] = TARGET_WEIGHT
        target_writer = (
            "\nThe TARGET VIDEO frames show a clip to take inspiration from and outdo. Work out from the frames what it "
            "does well (the action and how it develops, pacing, staging, camera movement, lighting, energy) and build "
            "that into your prompt in your own description. It is inspiration only: the video model never sees it, so "
            "do not give it a <Video N> label, and take subjects only from the reference images.\n")
        log(f"Target video: {args.target_video} ({tdur:.2f}s)")

    constraints = (
        f"DURATION LOCK: the clip is exactly {real_s:.2f} seconds. Timestamps are MM:SS.mmm and MM is always 00. "
        f"The latest allowed cut is 00:{max(real_s - 1.5, 0):06.3f}. Use at most {max(1, min(5, round(real_s / 2.5)))} shots. "
        f"Keep the main description near {budget} words; finishing shorter is fine.")
    unseen = ""
    if mode == "REF2VA" and (refs["video"] or refs["audio"] or args.ref_note):
        unseen = (f"\nThere are also {len(refs['video'])} reference video(s) (<Video N>) and {len(refs['audio'])} "
                  f"reference audio clip(s) (<Audio N>) that you cannot see or hear. Notes from the user: "
                  f"{args.ref_note or 'none given; refer to them only in general terms.'}")

    def write_valid(make_text, what):
        """Get a prompt from the LLM, asking once more if it breaks the format."""
        text, extra = make_text(None)
        issues = validate_prompt(text, labels, real_s)
        if issues:
            log(f"  {what} broke the format ({'; '.join(issues)}); asking for a fix")
            text, extra = make_text(issues)
            issues = validate_prompt(text, labels, real_s)
            if issues:
                log(f"  still not clean: {'; '.join(issues)} (using it anyway)")
        return text, extra

    def draft(issues):
        body = ref_parts + target_parts + [txt_part(
            f"GOAL:\n{goal}\n{unseen}{target_writer}\n\n{constraints}\n\nWrite the prompt now."
            + (f"\n\nYour previous attempt had these format errors, fix them: {'; '.join(issues)}" if issues else ""))]
        return clean_prompt(llm.chat(fmt, body, 0.7)), []

    if args.start_prompt:
        prompt, changes = clean_prompt(read_arg(args.start_prompt)), ["user-supplied starting prompt"]
    else:
        log("Drafting first prompt")
        prompt, changes = write_valid(draft, "draft")
        changes = ["initial draft"]

    seed = args.seed if args.seed is not None else random.getrandbits(48)
    best, history = None, []

    for it in range(1, args.iters + 1):
        idir = run_dir / f"iter_{it:02d}"
        idir.mkdir()
        if args.random_seed:
            seed = random.getrandbits(48)
        (idir / "prompt.txt").write_text(prompt, encoding="utf-8")
        log(f"--- iteration {it}/{args.iters} (seed {seed}) ---")
        log("Generating in ComfyUI")
        t0 = time.time()
        asset = comfy.generate(patch_workflow(wf, info, prompt, seed), args.gen_timeout)
        video = idir / asset["filename"]
        video.write_bytes(http_bytes(comfy.view_url(asset["filename"], asset.get("subfolder", ""), asset.get("type", "output"))))
        log(f"  done in {time.time() - t0:.0f}s -> {video.name}")

        frame_parts, vid_s = sample_frames(video, idir, "frame", args.frames, args.frame_size, "Result frame")

        log("Judging")
        judge_body = ([txt_part(f"GOAL:\n{goal}\n\nPROMPT USED:\n{prompt}\n")] + ref_parts + target_parts
                      + [txt_part(f"{args.frames} frames from the {vid_s:.2f}s result, in time order:")] + frame_parts)
        keys_line = "SCORES: {" + ", ".join(f'"{k}": 0' for k in SCORE_KEYS) + "}"
        ask = (f"Give your verdict now. The SCORES line must contain exactly these {len(SCORE_KEYS)} keys, "
               f"with your numbers in place of the zeros:\n{keys_line}")
        verdict, fix = None, ""
        for attempt in range(3):
            raw = llm.chat(judge_system(), judge_body + [txt_part(ask + fix)], 0.2)
            (idir / "judge_raw.txt").write_text(raw, encoding="utf-8")
            try:
                parsed = parse_judge(raw)
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
                log(f"  could not parse the verdict ({e}); retrying")
                fix = "\nYour previous answer did not follow the layout. Start with the SCORES line exactly as shown."
                continue
            verdict = parsed
            if not parsed["missing"]:
                break
            log(f"  verdict left out: {', '.join(parsed['missing'])}; asking again")
            fix = f"\nYour previous answer left out: {', '.join(parsed['missing'])}. Include every key."
        if verdict is None:
            raise SystemExit(f"The judge never returned a usable SCORES line. Its last answer is in {idir / 'judge_raw.txt'}")
        if verdict["missing"]:
            log(f"  WARNING: scoring this round without {', '.join(verdict['missing'])} (the judge kept omitting it)")

        rec = {"iter": it, "seed": seed, "total": verdict["total"], "scores": verdict["scores"],
               "problems": verdict["problems"], "good": verdict["good"], "changes": changes,
               "prompt": prompt, "video": str(video)}
        history.append(rec)
        (idir / "verdict.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        with open(run_dir / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        is_best = best is None or rec["total"] > best["total"]
        if is_best:
            best = rec
            (run_dir / "best_prompt.txt").write_text(prompt, encoding="utf-8")
        log(f"  score {rec['total']:.2f} {verdict['scores']}" + ("  <- best so far" if is_best else f"  (best is {best['total']:.2f}, iteration {best['iter']})"))
        if "vs_target" in verdict["scores"]:
            v = verdict["scores"]["vs_target"]
            log(f"  vs target: {v:.0f}/10 (" + ("beats it" if v > 5 else "on par" if v == 5 else "target still better") + ")")
        for p in verdict["problems"][:4]:
            log(f"    - {p}")

        if best["total"] >= args.target or it == args.iters:
            break

        trail = "\n".join(
            f"- iteration {h['iter']}: score {h['total']:.2f}; changes: {'; '.join(h['changes']) or 'n/a'}; "
            f"problems: {'; '.join(h['problems'][:3]) or 'none listed'}" for h in history)
        note = "" if is_best else (
            f"\nThe most recent attempt (iteration {it}) scored {rec['total']:.2f}, lower than the best. "
            f"Its changes did not help: {'; '.join(changes)}. Try a different fix.\n")

        push = "" if not args.escalate else (
            f"\n\nESCALATE: this is round {it + 1} of {args.iters}, and every round must go further than the last on: "
            f"{ESCALATE_AXIS}. The best prompt scored {best['scores'].get('escalation', 0):.0f}/10 on that axis. Raise it by a "
            f"clear step. Do it by changing what happens (harder, faster, larger actions, stronger reactions and "
            f"consequences, more aggressive camera movement and cutting), not by adding adjectives. This overrides the "
            f"instruction to leave working parts alone. Keep the clip length and shot limit: make the same number of "
            f"beats more intense, not more beats.")

        def revise(issues, _best=best, _trail=trail, _note=note, _push=push):
            body = ref_parts + target_parts + [txt_part(
                f"GOAL:\n{goal}\n{unseen}{target_writer}\n\n{constraints}\n\nATTEMPTS SO FAR:\n{_trail}\n{_note}\n"
                f"BEST PROMPT (iteration {_best['iter']}, score {_best['total']:.2f}):\n{_best['prompt']}\n\n"
                f"ITS PROBLEMS:\n" + "\n".join(f"- {p}" for p in _best["problems"]) + "\n\n"
                f"WHAT WORKS (keep):\n" + "\n".join(f"- {g}" for g in _best["good"]) + "\n\n" + REVISE_INSTRUCTIONS + _push
                + (f"\n\nYour previous answer had these format errors, fix them: {'; '.join(issues)}" if issues else ""))]
            try:
                return parse_revision(llm.chat(fmt.replace("Output the prompt only. No commentary, no markdown fences.",
                                                           "Use the answer layout the user asks for."), body, 0.7))
            except ValueError:
                return "", ["(unparseable revision)"]

        log("Revising")
        prompt, changes = write_valid(revise, "revision")
        if not prompt:
            raise SystemExit("The model did not return a usable revision twice.")

    log(f"Finished. Best: iteration {best['iter']} with {best['total']:.2f}")
    log(f"  video:  {best['video']}")
    log(f"  prompt: {run_dir / 'best_prompt.txt'}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nStopped.")
