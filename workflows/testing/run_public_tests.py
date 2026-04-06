#!/usr/bin/env python3
"""Test all 3 public repo workflows.

1. apply_embedding_qwen: airbrush @ strength 0.75, cfg 3.5
2. concept_tinting: airbrush @ strength 0.75, cfg 3.5, bias 0.3 vs no bias
3. multi_embedding: cyberfashion 0.50 + airbrush 0.75, cfg 3.5

Same prompt/seed throughout.
"""

import json
import urllib.request
import urllib.error
import time
import sys

SERVER = "http://127.0.0.1:8188"
PROMPT_TEXT = "portrait of a woman, dark hair, fashion photography"
SEED = 6000

def queue_prompt(workflow):
    payload = json.dumps({"prompt": workflow}).encode("utf-8")
    req = urllib.request.Request(
        f"{SERVER}/api/prompt",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    resp = urllib.request.urlopen(req)
    return json.loads(resp.read()).get("prompt_id")


def wait_for_completion(prompt_id, timeout=600):
    start = time.time()
    while time.time() - start < timeout:
        try:
            resp = urllib.request.urlopen(f"{SERVER}/api/history/{prompt_id}")
            history = json.loads(resp.read())
            if prompt_id in history:
                return history[prompt_id]
        except urllib.error.URLError:
            pass
        time.sleep(2)
    return None


def run(name, wf):
    print(f"\n--- {name} ---")
    prompt_id = queue_prompt(wf)
    if not prompt_id:
        print("  FAILED to queue")
        return
    result = wait_for_completion(prompt_id)
    if result:
        status = result.get("status", {}).get("status_str", "unknown")
        print(f"  Done ({status})")
    else:
        print("  TIMEOUT")


# Shared model loading nodes
def base_nodes():
    return {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": "qwen_image_fp8_e4m3fn.safetensors", "weight_dtype": "default"},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors", "type": "qwen_image", "device": "default"},
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": "qwen_image_vae.safetensors"},
        },
        # Positive prompt
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": PROMPT_TEXT, "clip": ["2", 0]},
        },
        # Negative (text-only)
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": PROMPT_TEXT, "clip": ["2", 0]},
        },
        "20": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": 1024, "height": 1024, "batch_size": 1},
        },
    }


def sampler_decode_save(positive_node, prefix):
    return {
        "30": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": [positive_node, 0],
                "negative": ["5", 0],
                "latent_image": ["20", 0],
                "seed": SEED,
                "control_after_generate": "fixed",
                "steps": 30,
                "cfg": 3.5,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "40": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["30", 0], "vae": ["3", 0]},
        },
        "50": {
            "class_type": "SaveImage",
            "inputs": {"images": ["40", 0], "filename_prefix": prefix},
        },
    }


def main():
    try:
        urllib.request.urlopen(f"{SERVER}/api/system_stats")
    except urllib.error.URLError:
        print(f"ERROR: ComfyUI not reachable at {SERVER}")
        sys.exit(1)

    print("=== Testing Public Repo Workflows ===")

    # Test 1: Apply Embedding (airbrush)
    wf = base_nodes()
    wf["10"] = {
        "class_type": "KinamixLoadEmbedding",
        "inputs": {"embedding_file": "airbrush1_8000.safetensors"},
    }
    wf["11"] = {
        "class_type": "KinamixApplyEmbeddingQwen",
        "inputs": {
            "conditioning": ["4", 0],
            "embedding": ["10", 0],
            "strength": 0.75,
            "seed": SEED,
            "curve": 1.25,
        },
    }
    wf.update(sampler_decode_save("11", "pub_test/apply_airbrush"))
    run("1. Apply Embedding (airbrush str=0.75 cfg=3.5)", wf)

    # Test 2: Concept Bias comparison — no bias
    wf = base_nodes()
    wf["10"] = {
        "class_type": "KinamixLoadEmbedding",
        "inputs": {"embedding_file": "airbrush1_8000.safetensors"},
    }
    wf["11"] = {
        "class_type": "KinamixApplyEmbeddingQwen",
        "inputs": {
            "conditioning": ["4", 0],
            "embedding": ["10", 0],
            "strength": 0.75,
            "seed": SEED,
            "curve": 1.25,
        },
    }
    wf.update(sampler_decode_save("11", "pub_test/bias_none"))
    run("2a. Concept Bias — NO bias (baseline)", wf)

    # Test 2b: With concept bias
    wf = base_nodes()
    wf["10"] = {
        "class_type": "KinamixLoadEmbedding",
        "inputs": {"embedding_file": "airbrush1_8000.safetensors"},
    }
    wf["12"] = {
        "class_type": "KinamixConceptBias",
        "inputs": {
            "conditioning": ["4", 0],
            "embedding": ["10", 0],
            "bias_strength": 0.3,
        },
    }
    wf["11"] = {
        "class_type": "KinamixApplyEmbeddingQwen",
        "inputs": {
            "conditioning": ["12", 0],
            "embedding": ["10", 0],
            "strength": 0.75,
            "seed": SEED,
            "curve": 1.25,
        },
    }
    wf.update(sampler_decode_save("11", "pub_test/bias_0.3"))
    run("2b. Concept Bias — bias_strength=0.3", wf)

    # Test 3: Multi Embedding (cyberfashion + airbrush)
    wf = base_nodes()
    wf["10"] = {
        "class_type": "KinamixMultiEmbeddingQwen",
        "inputs": {
            "conditioning": ["4", 0],
            "embedding_1": "fashioncyber_10k_step6000.safetensors",
            "strength_1": 0.50,
            "seed": SEED,
            "embedding_2": "airbrush1_8000.safetensors",
            "strength_2": 0.75,
            "curve": 1.25,
        },
    }
    wf.update(sampler_decode_save("10", "pub_test/multi_cyber50_air75"))
    run("3. Multi Embedding (cyber=0.50 + air=0.75 cfg=3.5)", wf)

    print("\n=== All tests complete. Images in output/pub_test/ ===")


if __name__ == "__main__":
    main()
