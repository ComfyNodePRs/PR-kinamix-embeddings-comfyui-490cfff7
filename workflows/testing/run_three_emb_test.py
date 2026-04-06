#!/usr/bin/env python3
"""Three-embedding blend test: cyber + airbrush1 + airbrush2_step6000.

CFG 4, seed 6000, same prompt as multi grid. Four combos:
  - equal third
  - cyber dominant
  - airbrush1 dominant
  - airbrush2 dominant
"""

import json
import urllib.request
import time

SERVER = "http://127.0.0.1:8188"
PROMPT = "portrait of a woman, dark hair, fashion photography"
SEED = 6000
CFG = 4.0

EMB_CYBER = "fashioncyber_10k_step6000.safetensors"
EMB_AIR1 = "airbrush1_8000.safetensors"
EMB_AIR2 = "airbrush2_10k_step6000.safetensors"

COMBOS = [
    (0.66, 0.66, 0.66, "equal"),
    (1.00, 0.66, 0.66, "cyber_dom"),
    (0.66, 1.00, 0.66, "air1_dom"),
    (0.66, 0.66, 1.00, "air2_dom"),
]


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
    print(f"=== 3-Emb Blend Test: {len(COMBOS)} images @ cfg={CFG} seed={SEED} ===\n")
    for n, (sc, sa1, sa2, label) in enumerate(COMBOS, 1):
        prefix = f"three_emb_test/{label}_c{sc:.2f}_a1{sa1:.2f}_a2{sa2:.2f}"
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
                               "embedding_1": EMB_CYBER, "strength_1": sc,
                               "embedding_2": EMB_AIR1, "strength_2": sa1,
                               "embedding_3": EMB_AIR2, "strength_3": sa2,
                               "seed": SEED}},
            "20": {"class_type": "EmptyLatentImage",
                   "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
            "30": {"class_type": "KSampler",
                   "inputs": {"model": ["1", 0], "positive": ["10", 0],
                               "negative": ["10", 1], "latent_image": ["20", 0],
                               "seed": SEED, "control_after_generate": "fixed",
                               "steps": 30, "cfg": CFG, "sampler_name": "euler",
                               "scheduler": "simple", "denoise": 1.0}},
            "40": {"class_type": "VAEDecode",
                   "inputs": {"samples": ["30", 0], "vae": ["3", 0]}},
            "50": {"class_type": "SaveImage",
                   "inputs": {"images": ["40", 0], "filename_prefix": prefix}},
        }
        print(f"[{n}/{len(COMBOS)}] {label} c={sc:.2f} a1={sa1:.2f} a2={sa2:.2f}")
        pid = queue(wf)
        r = wait(pid)
        print(f"  {r.get('status', {}).get('status_str', '?')}")
    print(f"\n=== Done. → output/three_emb_test/ ===")


if __name__ == "__main__":
    main()
