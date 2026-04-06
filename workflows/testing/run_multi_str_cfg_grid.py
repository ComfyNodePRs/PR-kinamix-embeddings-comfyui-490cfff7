#!/usr/bin/env python3
"""Multi-embedding strength vs CFG grid.

cyber step6000 + airbrush, 3 strength combos x 3 CFG = 9 images.
Uses KinamixMultiEmbeddingQwen from public repo.
Prompt: portrait of a woman, dark hair, fashion photography
Seed: 6000
"""

import json
import urllib.request
import urllib.error
import time
import sys

SERVER = "http://127.0.0.1:8188"
PROMPT = "portrait of a woman, dark hair, fashion photography"
SEED = 6000

STRENGTH_COMBOS = [
    (1.0, 0.33, "cyber100_air33"),
    (0.66, 0.66, "cyber66_air66"),
    (0.33, 1.0, "cyber33_air100"),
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
        except:
            pass
        time.sleep(2)


def main():
    urllib.request.urlopen(f"{SERVER}/api/system_stats")
    total = len(STRENGTH_COMBOS) * len(CFG_VALUES)
    print(f"=== Multi-Embed Grid: {total} images (3 strength combos x 3 CFG) ===")
    print(f"Seed: {SEED} | 30 steps | euler/simple | 1024x1024\n")

    n = 0
    for s_a, s_b, label in STRENGTH_COMBOS:
        for cfg in CFG_VALUES:
            n += 1
            prefix = f"multi_grid/{label}_cfg{cfg:.0f}"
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
                                   "embedding_1": "fashioncyber_10k_step6000.safetensors",
                                   "strength_1": s_a,
                                   "embedding_2": "airbrush1_8000.safetensors",
                                   "strength_2": s_b}},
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
            print(f"[{n}/{total}] cyber={s_a:.2f} air={s_b:.2f} cfg={cfg:.0f}")
            pid = queue(wf)
            r = wait(pid)
            print(f"  {r.get('status',{}).get('status_str','?')}")

    print(f"\n=== Done. {total} images → output/multi_grid/ ===")


if __name__ == "__main__":
    main()
