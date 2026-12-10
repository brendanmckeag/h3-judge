"""End-to-end tests: run h3_loop.py against mock ComfyUI and LLM servers and check what it sent.

    python tests/run_tests.py

Needs ffmpeg on PATH. Generates its own test media and workflows, starts the mocks on ports 18188 and
18000, and stops them when done. No real ComfyUI, GPU or LLM is involved.
"""
import atexit
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "h3_loop.py"
OUT, FX, ASSETS = HERE / "out", HERE / "fixtures", HERE / "assets"
BASE = ["--goal", "comic-book showdown: the boy taunts the dragon", "--comfy", "http://127.0.0.1:18188",
        "--llm-base", "http://127.0.0.1:18000/v1", "--model", "mock-model", "--api-key", "test-key",
        "--frames", "4", "--frame-size", "256", "--out", str(OUT / "runs"), "--gen-timeout", "60"]
results = []


def make_assets():
    ASSETS.mkdir(exist_ok=True)
    ff = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    jobs = {
        "render.mp4": ["-f", "lavfi", "-i", "testsrc=size=960x704:rate=24", "-f", "lavfi", "-i",
                       "sine=frequency=440:sample_rate=48000", "-t", "5.1667", "-c:v", "libx264",
                       "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest"],
        "target.mp4": ["-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30", "-t", "4", "-c:v", "libx264",
                       "-pix_fmt", "yuv420p"],
        "red_superboy_on_city_roof.png": ["-f", "lavfi", "-i", "color=c=red:s=640x480", "-frames:v", "1"],
        "mecha_dragon_lightning.png": ["-f", "lavfi", "-i", "color=c=blue:s=480x640", "-frames:v", "1"],
    }
    for name, args in jobs.items():
        if not (ASSETS / name).is_file():
            subprocess.run(ff + args + [str(ASSETS / name)], check=True)


def start_mocks():
    proc = subprocess.Popen([sys.executable, str(HERE / "mocks.py")])
    atexit.register(proc.terminate)
    for _ in range(50):
        try:
            urllib.request.urlopen("http://127.0.0.1:18000/v1/models", timeout=1)
            return
        except OSError:
            time.sleep(0.2)
    sys.exit("mock servers did not start (are ports 18188 and 18000 free?)")


shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir()
make_assets()
subprocess.run([sys.executable, str(HERE / "make_fixtures.py")], check=True, stdout=subprocess.DEVNULL)
start_mocks()


def posted_files():
    return sorted(OUT.glob("posted_*.json"), key=lambda p: int(p.stem.split("_")[1]))


def llm_lines():
    f = OUT / "llm.jsonl"
    return f.read_text().splitlines() if f.exists() else []


def run(name, fixture, extra=(), expect_ok=True):
    before_p, before_l = len(posted_files()), len(llm_lines())
    cmd = [sys.executable, str(SCRIPT), "--workflow", str(FX / fixture), *BASE, *extra]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    out = p.stdout + p.stderr
    new_posts = [json.loads(f.read_text()) for f in posted_files()[before_p:]]
    new_llm = [json.loads(x) for x in llm_lines()[before_l:]]
    ok = (p.returncode == 0) == expect_ok
    return {"name": name, "rc": p.returncode, "ok": ok, "out": out, "posts": new_posts, "llm": new_llm}


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))


def run_dir_of(r):
    line = next(l for l in r["out"].splitlines() if "Run folder:" in l)
    return Path(line.split("Run folder:", 1)[1].strip())


# 1. official reference-to-video template
r = run("r2v", "builtin_r2v.json", ["--iters", "3", "--seed", "1234", "--target", "10"])
check("r2v exits cleanly", r["ok"], r["out"][-1500:])
check("r2v detected as built-in REF2VA", "ComfyUI built-in MiniMax H3 Reference to Video" in r["out"] and "Mode REF2VA, 124 frames = 5.17s" in r["out"], r["out"][:800])
check("r2v three renders posted", len(r["posts"]) == 3, len(r["posts"]))
rd = run_dir_of(r) if r["ok"] else None
for i, wf in enumerate(r["posts"], 1):
    h = wf["136"]["inputs"]
    pr = (rd / f"iter_{i:02d}" / "prompt.txt").read_text(encoding="utf-8") if rd else None
    check(f"r2v round {i}: prompt literal matches prompt.txt", isinstance(h["prompt"], str) and h["prompt"] == pr)
    check(f"r2v round {i}: seed on RandomNoise", wf["129"]["inputs"]["noise_seed"] == 1234, wf["129"]["inputs"])
    check(f"r2v round {i}: length link untouched, refs untouched", h["length"] == ["131", 1] and h["ref_images.ref_image_0"] == ["137", 0])
    check(f"r2v round {i}: prompt box node left in place", wf["138"]["inputs"]["value"].endswith("own prompt"))
draft = next((x for x in r["llm"] if x["kind"] == "draft"), {})
check("r2v picture order matches slots", draft.get("picture_labels") == [
    "Reference image 1 = <Picture 1> (red_superboy_on_city_roof.png)",
    "Reference image 2 = <Picture 2> (mecha_dragon_lightning.png)"], draft.get("picture_labels"))
check("r2v writer gets duration lock 5.17s", draft.get("duration_lock", "").endswith("5.17 seconds"), draft.get("duration_lock"))
check("r2v draft call carried 2 images", draft.get("images") == 2, draft.get("images"))
check("r2v thinking off by default", draft.get("thinking") == {"enable_thinking": False})
judges = [x for x in r["llm"] if x["kind"] == "judge"]
check("r2v judge calls carry refs + 4 frames", judges and all(j["images"] == 6 for j in judges), [j["images"] for j in judges])
check("r2v best_prompt.txt and log.jsonl written", rd and (rd / "best_prompt.txt").exists() and len((rd / "log.jsonl").read_text().splitlines()) == 3)

# 2. reference slot fed through a resize node, keys out of order
r = run("r2v_resize", "builtin_r2v_resize.json", ["--iters", "1"])
draft = next((x for x in r["llm"] if x["kind"] == "draft"), {})
check("resize: exits cleanly", r["ok"], r["out"][-800:])
check("resize: traced through resize node, slot order kept", draft.get("picture_labels") == [
    "Reference image 1 = <Picture 1> (red_superboy_on_city_roof.png)",
    "Reference image 2 = <Picture 2> (mecha_dragon_lightning.png)"], draft.get("picture_labels"))

# 3. target video and escalation on the built-in template
r = run("r2v_target", "builtin_r2v.json", ["--iters", "2", "--target-video", str(HERE / "assets" / "target.mp4"), "--escalate", "ferocity", "--target", "10"])
judges = [x for x in r["llm"] if x["kind"] == "judge"]
check("target: exits cleanly", r["ok"], r["out"][-800:])
check("target: judge sees refs + target + result frames", judges and judges[0]["images"] == 2 + 4 + 4, [j["images"] for j in judges])
check("target: vs_target and escalation scored", "vs target:" in r["out"] and "'escalation'" in r["out"], r["out"][-1200:])

# 4. official text-to-video template (subgraph ids)
r = run("t2v", "builtin_t2v.json", ["--iters", "1", "--seed", "77"])
check("t2v exits cleanly", r["ok"], r["out"][-800:])
check("t2v detected as T2VA, 56 frames", "MiniMax H3 text-to-video" in r["out"] and "Mode T2VA, 56 frames = 2.33s" in r["out"], r["out"][:800])
wf = r["posts"][0] if r["posts"] else {}
check("t2v prompt literal set on subgraph node", wf and wf["140:131"]["inputs"]["prompt"].startswith("integrated_multimodal_description:"))
check("t2v seed set on subgraph RandomNoise", wf and wf["140:129"]["inputs"]["noise_seed"] == 77)
draft = next((x for x in r["llm"] if x["kind"] == "draft"), {})
check("t2v draft has no images", draft.get("images") == 0, draft.get("images"))

# 5. refusals and fallbacks
r = run("i2v", "builtin_i2v.json", ["--iters", "1"], expect_ok=False)
check("i2v refused with message", r["ok"] and "image-to-video" in r["out"] and not r["posts"], r["out"][-400:])
r = run("bad_ref", "builtin_r2v_bad_ref.json", ["--iters", "1"], expect_ok=False)
check("bad ref refused with message", r["ok"] and "Reference image slot 2" in r["out"] and not r["posts"], r["out"][-400:])
r = run("unknown_length", "builtin_r2v_unknown_length.json", ["--iters", "1"], expect_ok=False)
check("unknown length asks for --duration", r["ok"] and "--duration" in r["out"] and not r["posts"], r["out"][-400:])
r = run("duration_flag", "builtin_r2v_unknown_length.json", ["--iters", "1", "--duration", "5"])
check("--duration works and writes length 124", r["ok"] and r["posts"] and r["posts"][0]["136"]["inputs"]["length"] == 124, r["out"][-600:])
r = run("ui_save", "ui_save.json", ["--iters", "1"], expect_ok=False)
check("UI save rejected", r["ok"] and "Export (API)" in r["out"], r["out"][-300:])

# 6. DaSiWa Director still works
r = run("director", "director.json", ["--iters", "2", "--seed", "999", "--target", "10"])
check("director exits cleanly", r["ok"], r["out"][-800:])
check("director detected", "DaSiWa MiniMaxH3Director" in r["out"] and "Mode REF2VA, 124 frames" in r["out"], r["out"][:800])
wf = r["posts"][0] if r["posts"] else {}
check("director: override set, seed control set", wf and isinstance(wf["60"]["inputs"].get("external_prompt_overwrite"), str) and wf["61"]["inputs"].get("seed") == 999)
check("director: sampler seed link from seed control left alone", wf and wf["129"]["inputs"]["noise_seed"] == ["61", 0])
draft = next((x for x in r["llm"] if x["kind"] == "draft"), {})
check("director: picture order by slot", draft.get("picture_labels") == [
    "Reference image 1 = <Picture 1> (red_superboy_on_city_roof.png)",
    "Reference image 2 = <Picture 2> (mecha_dragon_lightning.png)"], draft.get("picture_labels"))
r = run("director_duration", "director.json", ["--iters", "1", "--duration", "5"], expect_ok=False)
check("director rejects --duration", r["ok"] and "Set the duration in the Director" in r["out"])

passed = sum(ok for _, ok, _ in results)
for name, ok, detail in results:
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"\n     {str(detail)[:1500]}"))
print(f"\n{passed}/{len(results)} checks passed")
sys.exit(0 if passed == len(results) else 1)
