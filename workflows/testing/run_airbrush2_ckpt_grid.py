#!/usr/bin/env python3
"""Airbrush2 checkpoint x CFG grid.

7 checkpoints (step1000..step7000) x CFG [3,4,5] = 21 images.
Single seed, full strength, KinamixMultiEmbeddingQwen with one slot
(uses the new DFG-style positive/negative outputs).
"""

import json
import urllib.request
import urllib.error
import time
import sys

SERVER = "http://127.0.0.1:8188"
PROMPT = "portrait of a woman, dark hair, fashion photography"
SEED = 6000

CHECKPOINTS = [
    "airbrush2_10k_step1000.safetensors",
    "airbrush2_10k_step2000.safetensors",
    "airbrush2_10k_step3000.safetensors",
    "airbrush2_10k_step4000.safetensors",
    "airbrush2_10k_step5000.safetensors",
    "airbrush2_10k_step6000.safetensors",
    "airbrush2_10k_step7000.safetensors",
]
CFG_VALUES = [3.0, 4.0, 5.0]


def queue(wf):
    payload = json.dumps({"prompt": wf}).encode("utf-8")
    req = urllib.request.Request(f"{SERVER}/api/prompt", data=payload,
                                headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req).read()).get("prompt_id")


def wait(pid, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = json.loads(urllib.request.urlopen(f"{SERVER}/api/history/{pid}").read())
            if pid in r:
                return r[pid]
        except Exception:
            pass
        time.sleep(2)


def main():
    urllib.request.urlopen(f"{SERVER}/api/system_stats")
    total = len(CHECKPOINTS) * len(CFG_VALUES)
    print(f"=== Airbrush2 Ckpt Grid: {total} images ({len(CHECKPOINTS)} ckpts x {len(CFG_VALUES)} CFG) ===")
    print(f"Seed: {SEED} | strength=1.0 | 30 steps | euler/simple | 1024x1024\n")

    n = 0
    for ckpt in CHECKPOINTS:
        step = ckpt.split("step")[1].split(".")[0]
        for cfg in CFG_VALUES:
            n += 1
            prefix = f"airbrush2_ckpt_grid/step{step}_cfg{cfg:.0f}"
            wf = {
                "1": {"class_type": "UNETLoader",
                      "inputs": {"unet_name": "qwen_image_fp8_e4m3fn.safetensors", "weight_dtype": "default"}},
                "2": {"class_type": "CLIPLoader",
                      "inputs": {"clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
                                 "type": "qwen_image", "device": "default"}},
                "3": {"class_type": "VAELoader",
                      "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
                "4": {"class_type": "CLIPTextEncode",
                      "inputs": {"text": PROMPT, "clip": ["2", 0]}},
                "10": {"class_type": "KinamixMultiEmbeddingQwen",
                       "inputs": {"conditioning": ["4", 0],
                                   "embedding_1": ckpt,
                                   "strength_1": 1.0,
                                   "seed": SEED}},
                "20": {"class_type": "EmptyLatentImage",
                       "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
                "30": {"class_type": "KSampler",
                       "inputs": {"model": ["1", 0], "positive": ["10", 0],
                                   "negative": ["10", 1], "latent_image": ["20", 0],
                                   "seed": SEED, "control_after_generate": "fixed",
                                   "steps": 30, "cfg": cfg, "sampler_name": "euler",
                                   "scheduler": "simple", "denoise": 1.0}},
                "40": {"class_type": "VAEDecode",
                       "inputs": {"samples": ["30", 0], "vae": ["3", 0]}},
                "50": {"class_type": "SaveImage",
                       "inputs": {"images": ["40", 0], "filename_prefix": prefix}},
            }
            print(f"[{n}/{total}] step{step} cfg={cfg:.0f}")
            pid = queue(wf)
            r = wait(pid)
            print(f"  {r.get('status', {}).get('status_str', '?')}")

    print(f"\n=== Done. {total} images → output/airbrush2_ckpt_grid/ ===")


if __name__ == "__main__":
    main()
