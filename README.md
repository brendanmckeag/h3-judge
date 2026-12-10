# h3-judge

`h3_loop.py` is a single-file Python script that improves MiniMax H3 video prompts in a loop. A vision LLM writes a prompt, ComfyUI renders it, the LLM scores frames sampled from the result against your goal, and then it rewrites the best prompt so far. The loop stops after a set number of rounds or when the score reaches a target.

- **Workflows:** ComfyUI's built-in **MiniMax H3: Reference to Video** and **MiniMax H3: Text to Video** templates, which need no custom nodes. The DaSiWa `MiniMaxH3Director` workflow from ComfyUI-DaSiWa-Nodes also works. The script detects which one you exported.
- **LLM:** any OpenAI-compatible chat endpoint that accepts images, such as vLLM on a Runpod pod. The script was developed against `Qwen/Qwen3.8-Flash-Next`.
- **Where things run:** ComfyUI can be on your own PC or on a pod. The script only needs its address, and it only makes outbound calls.

## Requirements

- Python 3.9 or newer, standard library only
- `ffmpeg` and `ffprobe` on PATH
- ComfyUI with the H3 model files ([Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3))
- A vision LLM behind an OpenAI-compatible API, with its API key

## Quick start

1. In ComfyUI, load **MiniMax H3: Reference to Video** from the template browser. Put your references in its Load Image nodes and set the duration and resolution. You can leave the prompt box as it is, because the script replaces it.
2. Export the workflow with **Workflow → Export (API)**. Export again whenever you change the references.
3. Make the LLM reachable. For example, open an SSH tunnel to the pod and check it answers:

   ```
   ssh -N -L 8000:localhost:8000 root@<ip> -p <port> -i ~/.ssh/id_ed25519
   curl http://127.0.0.1:8000/v1/models -H "Authorization: Bearer $LLM_API_KEY"
   ```

4. Run the loop:

   ```
   export LLM_API_KEY=...
   python h3_loop.py --workflow h3_api.json --goal @goal.txt \
     --llm-base http://127.0.0.1:8000/v1 --model Qwen/Qwen3.8-Flash-Next --iters 6
   ```

   On Windows, use `set LLM_API_KEY=...` and end continued lines with `^` instead of `\`.

If ComfyUI runs on a pod, pass its address with `--comfy`. That can be a tunnelled port such as `http://127.0.0.1:8188` or a Runpod proxy URL. Runpod's HTTP proxy closes requests that take more than 100 seconds to start answering. That's fine for ComfyUI, but long LLM calls can hit it, so reach the LLM through a tunnel or a TCP port.

## How a round works

1. **Write.** The LLM sees the reference images (numbered to match H3's `<Picture N>` tags), the goal and the exact clip length. It writes a prompt in H3's caption format: six sections for reference-to-video, three for text-to-video. The script checks the format and asks for one fix if it's broken.
2. **Generate.** The prompt and seed go into a copy of the workflow, and the script queues it on ComfyUI, waits for that job, and downloads the video.
3. **Judge.** ffmpeg samples evenly spaced frames. The LLM scores them from 1 to 10 on goal match, reference fidelity, motion, artifacts and composition, lists problems with frame times, and says what is working.
4. **Revise.** The LLM rewrites the best-scoring prompt so far, not the latest one, using its problems and a trail of earlier attempts.

The seed stays fixed across rounds by default, so score changes come from the prompt.

## How judging works

The judge is the same LLM as the writer, called with a different system prompt and a low temperature (0.2). Each render is judged once, with a retry if the reply is incomplete. The judge isn't a separate model or service.

### What the judge sees

Each judge call contains, in this order:

- the goal and the exact prompt used for this render
- the reference images, labelled `<Picture 1>`, `<Picture 2>` and so on
- the target video's frames, if you passed `--target-video`
- frames from the render, each labelled with its time, such as `Result frame at 2.26s`

Frames are taken from the middle of equal slices of the clip. With the default 8 frames on a 5.17 s clip, that's 0.32 s, 0.97 s, 1.61 s and so on up to 4.84 s. The judge never hears the audio and is told not to score it.

### The scores and the total

The judge scores every key from 1 to 10, where 5 is mediocre, 8 is good and 10 is flawless. The script then computes the weighted total itself:

```
total = sum(score × weight) / sum(weight)
```

With the default keys, a round scored goal_match 7, reference_fidelity 8, motion 6, artifacts 9 and composition 7 totals (21 + 16 + 12 + 18 + 7) / 10 = 7.4. The total is on the same 1 to 10 scale as the scores, so `--target` compares against it directly.

| Key | Weight | Present when | What the judge is asked |
|---|---|---|---|
| `goal_match` | 3 | always | Does the video show what the goal asks for, including mood and action? |
| `reference_fidelity` | 2 | always | Do subjects match the reference pictures in identity, outfit, colours and style? Scored 5 when there are no references |
| `motion` | 2 | always | Is there clear, purposeful movement between frames, rather than a near-static or looping clip? |
| `artifacts` | 2 | always | Is it free of melted hands or faces, extra limbs, flicker, garbled text and morphing? 10 is clean |
| `composition` | 1 | always | Framing, lighting, readability |
| `vs_target` | 3 | `--target-video` | Compared with the target clip: 5 is on par, below 5 the target is better, above 5 the render beats it |
| `escalation` | 3 | `--escalate` | How far it goes on your axis: 1 is tame, 10 is as extreme as the clip length allows |

Text-to-video runs have no references, so the judge is told to give `reference_fidelity` a 5. The best possible total is then 9.0, which only a perfect score on every other key reaches. Lower `--target`, for example to 8.5, if you want those runs to stop early.

Besides the scores, the judge writes two lists. `PROBLEMS` holds concrete faults, each with the frame time where it shows, most important first. `GOOD` holds what is working and should be kept. The reviser gets both lists for the best round so far, plus the first three problems of every earlier round. The console shows the first four problems of each round.

### When the reply is incomplete

The judge gets up to three tries per round:

- **The layout is wrong.** If there's no `SCORES:` line, the JSON doesn't parse, or fewer than three keys have usable numbers, the script asks again and reminds the judge of the layout.
- **A key is missing.** The script asks again and names the missing key.
- **Still missing after three tries.** The round is scored on the keys that are present, and the weights are rescaled to match. A warning is printed.
- **Never usable.** If no reply is usable, the run stops. The last reply is in that round's `judge_raw.txt`.

Scores outside 1 to 10 are clamped, and key names are matched without regard to case.

### Adding, removing or reweighting keys

All score keys and their weights live in `SCORE_KEYS` near the top of `h3_loop.py`. Their descriptions live in `JUDGE_SYSTEM` just below it. Adding a key takes two edits.

1. Add the key and its weight to `SCORE_KEYS`. Use lowercase with underscores:

   ```python
   SCORE_KEYS = {"goal_match": 3, "reference_fidelity": 2, "motion": 2, "artifacts": 2, "composition": 1,
                 "subject_orientation": 2}
   ```

2. Add a bullet with the same name to the list in `JUDGE_SYSTEM`, saying what to judge:

   ```
   - subject_orientation: do subjects face and look where the goal and prompt say, rather than turning toward the camera? In PROBLEMS, name the frames where someone faces the wrong way.
   ```

The rest follows automatically: the example `SCORES:` line, the request for exactly these keys, the retries, the weighted total and the logs.

Some tips for writing keys:

- **Ask for something visible in a still frame.** The judge only sees stills, so it can't judge smoothness, timing or sound.
- **Say what to put in PROBLEMS.** Ending the bullet with an instruction such as "In PROBLEMS, name the frames where…" gives the reviser something concrete to fix. The built-in `vs_target` and `escalation` rules do this.
- **Keep at least three keys.** A reply with fewer than three usable scores counts as unparseable.
- **To remove a key,** delete it from `SCORE_KEYS` and delete its bullet.
- **To reweight a key,** change its number. Only the ratios between weights matter.

### Configuring the judge

| What | Where | Default |
|---|---|---|
| Frames per render | `--frames` | 8 |
| Frame size (long side, px) | `--frame-size` | 768 |
| Stop score | `--target` | 9.0 |
| Maximum rounds | `--iters` | 6 |
| Compare against a clip | `--target-video` | off |
| Push one quality every round | `--escalate "axis"` | off |
| Reasoning before scoring | `--think low`, `medium` or `xhigh`, with `--max-tokens` of 16000 or more | off |
| Model and endpoint | `--model`, `--llm-base`, `--api-key` | shared with the writer |
| Score keys and weights | `SCORE_KEYS` in the script | see the table above |
| Rubric text | `JUDGE_SYSTEM` in the script | see the table above |
| `vs_target` weight and wording | `TARGET_WEIGHT`, `TARGET_RULE` | 3 |
| `escalation` weight and wording | `ESCALATE_WEIGHT`, `ESCALATE_RULE` | 3 |
| Judge temperature | the `0.2` in the judge's `llm.chat(...)` call | 0.2 |

More frames give the judge a better view of motion, but every frame is an image in every judge call. With `--target-video`, the target's frames come on top of the render's, so 48 frames means about 100 images per call.

## Options

| Option | Default | What it does |
|---|---|---|
| `--workflow` | required | API-format export of the workflow |
| `--goal` | required | What the video should show; text or `@file.txt` |
| `--llm-base` | required | OpenAI-compatible base URL ending in `/v1` |
| `--model` | required | Model name as the server lists it |
| `--api-key` | `LLM_API_KEY` | Bearer key for the LLM server |
| `--comfy` | `http://127.0.0.1:8188` | ComfyUI address: local, tunnelled or proxy |
| `--iters` | 6 | Maximum rounds |
| `--target` | 9.0 | Stop early when the best weighted score reaches this; use 10 to run every round |
| `--seed` / `--random-seed` | one random seed, reused | Fix the seed, or change it every round |
| `--frames` | 8 | Frames sampled per video for the judge |
| `--frame-size` | 768 | Long side of each frame in pixels |
| `--target-video` | none | A clip to take inspiration from and try to beat (adds a `vs_target` score) |
| `--escalate` | none | An axis to push further every round, such as `"ferocity of the fight"` (adds an `escalation` score) |
| `--ref-note` | none | Describes video or audio references the LLM can't see |
| `--start-prompt` | none | `@file` with a prompt to start from instead of a fresh draft |
| `--think` | off | Model reasoning: off, low, medium or xhigh. Raise `--max-tokens` to 16000 or more when it's on |
| `--max-tokens` | 6000 | Reply budget per LLM call |
| `--gen-timeout` | 3600 | Seconds to wait for one ComfyUI job, including queue time |
| `--duration` | read from the workflow | Clip length in seconds, if the script can't read it; also written into the workflow |
| `--out` | `h3_runs` | Folder for run output |

Each run writes a timestamped folder containing `best_prompt.txt`, `log.jsonl`, the reference and target frames, and one `iter_NN` folder per round. Each round's folder holds the prompt, the video, the sampled frames, `verdict.json` and the judge's raw reply.

## Limits

- The judge sees still frames only. It can't assess smoothness, flicker or lip sync, and it never hears the audio.
- The same model writes the prompts and grades the results, so treat the scores as a way to rank attempts.
- Only reference-to-video and text-to-video are supported. If a first or last frame is connected, the workflow is image-to-video, and the script stops.
- Ctrl+C stops the script but leaves the current ComfyUI job running.

## Tests

```
python tests/run_tests.py
```

This runs the script end to end against mock ComfyUI and LLM servers, using workflows modelled on the official H3 templates and on a DaSiWa Director export. It needs ffmpeg and free ports 18188 and 18000. No GPU, ComfyUI or model is involved.

## Status

The DaSiWa workflow has rendered and been judged on real hardware. Support for the built-in templates has so far only been tested against the mock servers.
