#!/usr/bin/env python3
"""Make pictures with a running ComfyUI (CPU) and report how long each takes.
  python tools/comfy.py SIZE STEPS [prompts.txt]    one image per non-empty line of prompts.txt (or one demo image)
Images land in ComfyUI/output/. Video is many pictures in a row, so seconds-per-step also sizes any future AI video."""
import json, sys, time, urllib.request

URL, CKPT = 'http://127.0.0.1:8188', 'v1-5-pruned-emaonly-fp16.safetensors'
SIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 256
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 10
PROMPTS = [l.strip() for l in open(sys.argv[3], encoding='utf-8')] if len(sys.argv) > 3 else ['a red vintage car on a coastal road at sunset, cinematic']
PROMPTS = [p for p in PROMPTS if p] or ['a red vintage car on a coastal road at sunset, cinematic']


def workflow(text, i):
    return {
      '1': {'class_type': 'CheckpointLoaderSimple', 'inputs': {'ckpt_name': CKPT}},
      '2': {'class_type': 'CLIPTextEncode', 'inputs': {'text': text, 'clip': ['1', 1]}},
      '3': {'class_type': 'CLIPTextEncode', 'inputs': {'text': 'blurry, low quality, text, watermark, distorted', 'clip': ['1', 1]}},
      '4': {'class_type': 'EmptyLatentImage', 'inputs': {'width': SIZE, 'height': SIZE, 'batch_size': 1}},
      '5': {'class_type': 'KSampler', 'inputs': {'model': ['1', 0], 'positive': ['2', 0], 'negative': ['3', 0], 'latent_image': ['4', 0],
            'seed': 7 + i, 'steps': STEPS, 'cfg': 7.0, 'sampler_name': 'euler', 'scheduler': 'normal', 'denoise': 1.0}},
      '6': {'class_type': 'VAEDecode', 'inputs': {'samples': ['5', 0], 'vae': ['1', 2]}},
      '7': {'class_type': 'SaveImage', 'inputs': {'images': ['6', 0], 'filename_prefix': f'img{i + 1:02d}'}},
    }


def call(path, data=None):
    req = urllib.request.Request(URL + path, data=json.dumps(data).encode() if data else None, headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=60))


for i, text in enumerate(PROMPTS):
    t0 = time.time()
    pid = call('/prompt', {'prompt': workflow(text, i)})['prompt_id']
    print(f'[{i + 1}/{len(PROMPTS)}] {SIZE}x{SIZE}, {STEPS} steps: {text[:60]}', flush=True)
    while True:
        h = call(f'/history/{pid}')
        if pid in h:
            break
        if time.time() - t0 > 3000:
            sys.exit('Gave up after 50 minutes on one image.')
        time.sleep(5)
    st = h[pid].get('status', {})
    if st.get('status_str') != 'success':
        sys.exit('ComfyUI reported a problem: ' + json.dumps(st.get('messages', st))[:800])
    secs = time.time() - t0
    print(f'    done in {secs:.0f}s ({secs / STEPS:.1f}s per step{", includes model load" if i == 0 else ""})', flush=True)
