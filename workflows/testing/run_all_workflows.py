#!/usr/bin/env python3
"""Test all 3 public workflow designs with real embeddings.

1. apply_embedding_qwen: airbrush, str=0.75, cfg=3.5
2. concept_tinting: airbrush — no bias vs bias=0.3 (2 images)
3. multi_embedding: cyberfashion str=0.50 + airbrush str=0.75, cfg=3.5

All use: same prompt, seed=6000, 30 steps, euler/simple, 1024x1024
"""

import json
import urllib.request
import urllib.error
import time
import sys

SERVER = "http://127.0.0.1:8188"
PROMPT = "portrait of a woman, dark hair, fashion photography"
SEED = 6000


def queue(wf):
    payload = json.dumps({"prompt": wf}).encode("utf-8")
    req = urllib.request.Request(f"{SERVER}/api/prompt", data=payload,
                                headers={"Content-Type": "application/json"})
    try:
        resp = urllib.request.urlopen(req)
        return json.loads(resp.read()).get("prompt_id")
    except urllib.error.HTTPError as e:
        print(f"  ERROR {e.code}: {e.read().decode()[:200]}")
        return None


def wait(pid, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            resp = urllib.request.urlopen(f"{SERVER}/api/history/{pid}")
            h = json.loads(resp.read())
            if pid in h:
                return h[pid]
        except:
            pass
        time.sleep(2)
    return None


def run(name, wf):
    print(f"\n=== {name} ===")
    pid = queue(wf)
    if not pid:
        print("  QUEUE FAILED")
        return False
    r = wait(pid)
    if r:
        s = r.get("status", {}).get("status_str", "?")
        print(f"  {s}")
        return s == "success"
    print("  TIMEOUT")
    return False


def model_nodes():
    """Shared model loading."""
    return {
        "1": {"class_type": "UNETLoader",
              "inputs": {"unet_name": "qwen_image_fp8_e4m3fn.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
                         "type": "qwen_image", "device": "default"}},
        "3": {"class_type": "VAELoader",
              "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "20": {"class_type": "EmptyLatentImage",
               "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
    }


def tail(pos_node, neg_node, prefix):
    """KSampler → VAEDecode → SaveImage."""
    return {
        "30": {"class_type": "KSampler",
               "inputs": {"model": ["1", 0], "positive": [pos_node, 0],
                           "negative": [neg_node, 0], "latent_image": ["20", 0],
                           "seed": SEED, "control_after_generate": "fixed",
                           "steps": 30, "cfg": 3.5, "sampler_name": "euler",
                           "scheduler": "simple", "denoise": 1.0}},
        "40": {"class_type": "VAEDecode",
               "inputs": {"samples": ["30", 0], "vae": ["3", 0]}},
        "50": {"class_type": "SaveImage",
               "inputs": {"images": ["40", 0], "filename_prefix": prefix}},
    }


def main():
    try:
        urllib.request.urlopen(f"{SERVER}/api/system_stats")
    except:
        print("ComfyUI not reachable"); sys.exit(1)

    results = []

    # ─── 1. Apply Embedding ───
    wf = model_nodes()
    wf["4"] = {"class_type": "CLIPTextEncode",
               "inputs": {"text": PROMPT, "clip": ["2", 0]}}
    wf["5"] = {"class_type": "CLIPTextEncode",
               "inputs": {"text": PROMPT, "clip": ["2", 0]}}
    wf["10"] = {"class_type": "KinamixLoadEmbedding",
                "inputs": {"embedding_file": "airbrush1_8000.safetensors"}}
    wf["11"] = {"class_type": "KinamixApplyEmbeddingQwen",
                "inputs": {"conditioning": ["4", 0], "embedding": ["10", 0],
                            "strength": 0.75, "seed": SEED, "curve": 1.25}}
    wf.update(tail("11", "5", "wf_test/1_apply"))
    results.append(("Apply Embedding", run("1. Apply Embedding (airbrush str=0.75)", wf)))

    # ─── 2a. Concept Bias — no bias ───
    wf = model_nodes()
    wf["4"] = {"class_type": "CLIPTextEncode",
               "inputs": {"text": PROMPT, "clip": ["2", 0]}}
    wf["5"] = {"class_type": "CLIPTextEncode",
               "inputs": {"text": PROMPT, "clip": ["2", 0]}}
    wf["10"] = {"class_type": "KinamixLoadEmbedding",
                "inputs": {"embedding_file": "airbrush1_8000.safetensors"}}
    wf["11"] = {"class_type": "KinamixApplyEmbeddingQwen",
                "inputs": {"conditioning": ["4", 0], "embedding": ["10", 0],
                            "strength": 0.75, "seed": SEED, "curve": 1.25}}
    wf.update(tail("11", "5", "wf_test/2a_no_bias"))
    results.append(("Concept Bias (none)", run("2a. No Concept Bias (baseline)", wf)))

    # ─── 2b. Concept Bias — bias=0.3 ───
    wf = model_nodes()
    wf["4"] = {"class_type": "CLIPTextEncode",
               "inputs": {"text": PROMPT, "clip": ["2", 0]}}
    wf["5"] = {"class_type": "CLIPTextEncode",
               "inputs": {"text": PROMPT, "clip": ["2", 0]}}
    wf["10"] = {"class_type": "KinamixLoadEmbedding",
                "inputs": {"embedding_file": "airbrush1_8000.safetensors"}}
    wf["12"] = {"class_type": "KinamixConceptBias",
                "inputs": {"conditioning": ["4", 0], "embedding": ["10", 0],
                            "bias_strength": 0.3}}
    wf["11"] = {"class_type": "KinamixApplyEmbeddingQwen",
                "inputs": {"conditioning": ["12", 0], "embedding": ["10", 0],
                            "strength": 0.75, "seed": SEED, "curve": 1.25}}
    wf.update(tail("11", "5", "wf_test/2b_bias_0.3"))
    results.append(("Concept Bias (0.3)", run("2b. Concept Bias = 0.3", wf)))

    # ─── 2c. Concept Bias — bias=0.6 (stronger) ───
    wf = model_nodes()
    wf["4"] = {"class_type": "CLIPTextEncode",
               "inputs": {"text": PROMPT, "clip": ["2", 0]}}
    wf["5"] = {"class_type": "CLIPTextEncode",
               "inputs": {"text": PROMPT, "clip": ["2", 0]}}
    wf["10"] = {"class_type": "KinamixLoadEmbedding",
                "inputs": {"embedding_file": "airbrush1_8000.safetensors"}}
    wf["12"] = {"class_type": "KinamixConceptBias",
                "inputs": {"conditioning": ["4", 0], "embedding": ["10", 0],
                            "bias_strength": 0.6}}
    wf["11"] = {"class_type": "KinamixApplyEmbeddingQwen",
                "inputs": {"conditioning": ["12", 0], "embedding": ["10", 0],
                            "strength": 0.75, "seed": SEED, "curve": 1.25}}
    wf.update(tail("11", "5", "wf_test/2c_bias_0.6"))
    results.append(("Concept Bias (0.6)", run("2c. Concept Bias = 0.6", wf)))

    # ─── 3. Multi Embedding ───
    wf = model_nodes()
    wf["4"] = {"class_type": "CLIPTextEncode",
               "inputs": {"text": PROMPT, "clip": ["2", 0]}}
    wf["5"] = {"class_type": "CLIPTextEncode",
               "inputs": {"text": PROMPT, "clip": ["2", 0]}}
    wf["10"] = {"class_type": "KinamixMultiEmbeddingQwen",
                "inputs": {"conditioning": ["4", 0],
                            "embedding_1": "fashioncyber_10k_step6000.safetensors",
                            "strength_1": 0.50,
                            "seed": SEED,
                            "embedding_2": "airbrush1_8000.safetensors",
                            "strength_2": 0.75,
                            "curve": 1.25}}
    wf.update(tail("10", "5", "wf_test/3_multi"))
    results.append(("Multi Embedding", run("3. Multi Embedding (cyber=0.50 + air=0.75)", wf)))

    # Summary
    print("\n" + "=" * 50)
    print("RESULTS:")
    for name, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'} — {name}")
    print("=" * 50)


if __name__ == "__main__":
    main()
