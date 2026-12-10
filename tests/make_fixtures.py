"""API-format workflows for the tests, modelled on ComfyUI's official H3 templates and a DaSiWa Director export."""
import json
from pathlib import Path

FX = Path(__file__).parent / "fixtures"
FX.mkdir(exist_ok=True)
MATH = "max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17"


def common(h3_id, prefix=""):
    p = lambda i: f"{prefix}{i}"
    return {
        p(119): {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"}},
        p(120): {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
        p(127): {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_ref2va_pruned_int8_convrot.safetensors", "weight_dtype": "default"}},
        p(128): {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "default"}},
        p(129): {"class_type": "RandomNoise", "inputs": {"noise_seed": 261662374822964}},
        p(123): {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
        p(124): {"class_type": "BasicScheduler", "inputs": {"scheduler": "simple", "steps": 20, "denoise": 1, "model": [p(127), 0]}},
        p(126): {"class_type": "BasicGuider", "inputs": {"model": [p(127), 0], "conditioning": [h3_id, 0]}},
        p(125): {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": [p(129), 0], "guider": [p(126), 0], "sampler": [p(123), 0], "sigmas": [p(124), 0], "latent_image": [h3_id, 1]}},
        p(122): {"class_type": "VAEDecode", "inputs": {"samples": [p(125), 0], "vae": [p(119), 0]}},
        p(121): {"class_type": "VAEDecodeAudio", "inputs": {"samples": [p(125), 0], "vae": [p(120), 0]}},
        p(130): {"class_type": "CreateVideo", "inputs": {"fps": 24, "images": [p(122), 0], "audio": [p(121), 0]}},
        "92": {"class_type": "SaveVideo", "inputs": {"filename_prefix": "video/MiniMax_H3", "format": "auto", "codec": "auto", "video": [p(130), 0]}},
        p(131): {"class_type": "ComfyMathExpression", "inputs": {"expression": MATH, "values.a": [p(132), 0]}},
        p(132): {"class_type": "PrimitiveFloat", "inputs": {"value": 5}},
        p(115): {"class_type": "ResolutionSelector", "inputs": {"aspect_ratio": "16:9 (Widescreen)", "megapixels": 0.4, "multiple": 32}},
    }


# Official reference-to-video template, as exported
r2v = common("136")
r2v.update({
    "136": {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {
        "clip": ["128", 0], "vae": ["119", 0], "audio_vae": ["120", 0],
        "ref_images.ref_image_0": ["137", 0], "ref_images.ref_image_1": ["139", 0],
        "prompt": ["138", 0], "width": ["115", 0], "height": ["115", 1], "length": ["131", 1],
        "ref_image_size": "match"}},
    "137": {"class_type": "LoadImage", "inputs": {"image": "red_superboy_on_city_roof.png"}},
    "139": {"class_type": "LoadImage", "inputs": {"image": "mecha_dragon_lightning.png"}},
    "138": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "Bold comic-book ink style, the template's own prompt"}},
})
(FX / "builtin_r2v.json").write_text(json.dumps(r2v, indent=1))

# Same, but slot 2 goes through a resize node and slot 1 is fed from a node reused elsewhere; slots listed out of order
r2v_resize = json.loads(json.dumps(r2v))
h = r2v_resize["136"]["inputs"]
del h["ref_images.ref_image_0"], h["ref_images.ref_image_1"]
h["ref_images.ref_image_1"] = ["140", 0]
h["ref_images.ref_image_0"] = ["137", 0]
r2v_resize["140"] = {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": ["139", 0], "upscale_method": "lanczos", "megapixels": 1}}
(FX / "builtin_r2v_resize.json").write_text(json.dumps(r2v_resize, indent=1))

# Reference slot fed by something other than Load Image
r2v_bad = json.loads(json.dumps(r2v))
r2v_bad["141"] = {"class_type": "EmptyImage", "inputs": {"width": 512, "height": 512, "batch_size": 1, "color": 0}}
r2v_bad["136"]["inputs"]["ref_images.ref_image_1"] = ["141", 0]
(FX / "builtin_r2v_bad_ref.json").write_text(json.dumps(r2v_bad, indent=1))

# Length wired from a node the script can't evaluate
r2v_len = json.loads(json.dumps(r2v))
r2v_len["142"] = {"class_type": "SomeCustomSecondsToFrames", "inputs": {"seconds": 5}}
r2v_len["136"]["inputs"]["length"] = ["142", 0]
(FX / "builtin_r2v_unknown_length.json").write_text(json.dumps(r2v_len, indent=1))

# Official text-to-video template: a subgraph, flattened into compound ids, prompt promoted to a literal
t2v = {k: v for k, v in common("140:131", "140:").items()}
t2v["140:131"] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
    "clip": ["140:128", 0], "vae": ["140:119", 0], "prompt": "Realistic live-action cinematic look, the template's own prompt",
    "width": 1344, "height": 768, "length": ["140:132x", 1]}}
t2v["140:132x"] = {"class_type": "ComfyMathExpression", "inputs": {"expression": MATH, "values.a": ["140:133", 0]}}
t2v["140:133"] = {"class_type": "PrimitiveFloat", "inputs": {"value": 2}}
t2v["140:129"]["inputs"]["noise_seed"] = 1
(FX / "builtin_t2v.json").write_text(json.dumps(t2v, indent=1))

# Image-to-video: first frame connected -> must be refused
i2v = json.loads(json.dumps(t2v))
i2v["140:131"]["inputs"]["first_frame"] = ["150", 0]
i2v["150"] = {"class_type": "LoadImage", "inputs": {"image": "red_superboy_on_city_roof.png"}}
(FX / "builtin_i2v.json").write_text(json.dumps(i2v, indent=1))

# DaSiWa Director workflow: seed control feeds the sampler's noise by link
timeline = {"items": [
    {"type": "image", "value": "mecha_dragon_lightning.png", "slot": 2},
    {"type": "image", "value": "red_superboy_on_city_roof.png", "slot": 1}],
    "continuity": {"operation": "new"}}
director = common("60")
director.pop("140", None)
director.update({
    "60": {"class_type": "MiniMaxH3Director", "inputs": {"mode": "REF2VA", "duration": 5, "timeline_data": json.dumps(timeline), "clip": ["128", 0]}},
    "61": {"class_type": "DaSiWa_SeedControl", "inputs": {"seed_mode": "fixed"}},
})
director["129"]["inputs"]["noise_seed"] = ["61", 0]
(FX / "director.json").write_text(json.dumps(director, indent=1))

# Normal UI save, which the script must reject
(FX / "ui_save.json").write_text(json.dumps({"nodes": [], "links": [], "version": 0.4}))
print("fixtures:", sorted(p.name for p in FX.iterdir()))
