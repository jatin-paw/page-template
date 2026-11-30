#!/usr/bin/env python3
"""Can ComfyUI understand a video? Take a few frames and ask a vision model (Florence-2, loaded in ComfyUI) to describe each one.
Writes out/understand-<name>.json and .txt. Needs a running ComfyUI (CPU) with the ComfyUI-Florence2 node, and ffmpeg.

  python tools/understand.py video-ref/clip.mp4 [--every 2] [--max 6]
"""
import argparse, glob, json, os, shutil, subprocess, sys, time, urllib.request

URL = 'http://127.0.0.1:8188'
MODEL = os.environ.get('FLORENCE_MODEL', 'microsoft/Florence-2-base')


def call(path, data=None):
    req = urllib.request.Request(URL + path, data=json.dumps(data).encode() if data else None, headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=120))


def frames(video, every, mx, dest):
    os.makedirs(dest, exist_ok=True)
    for f in glob.glob(os.path.join(dest, 'uf_*.jpg')): os.remove(f)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', video, '-vf', f'fps=1/{every},scale=768:-2', '-frames:v', str(mx), os.path.join(dest, 'uf_%02d.jpg')], check=True)
    return sorted(os.path.basename(f) for f in glob.glob(os.path.join(dest, 'uf_*.jpg')))


def prompt(image, task):
    return {
        '1': {'class_type': 'DownloadAndLoadFlorence2Model', 'inputs': {'model': MODEL, 'precision': 'fp32', 'attention': 'sdpa'}},
        '2': {'class_type': 'LoadImage', 'inputs': {'image': image}},
        '3': {'class_type': 'Florence2Run', 'inputs': {'image': ['2', 0], 'florence2_model': ['1', 0], 'text_input': '', 'task': task, 'fill_mask': False,
              'keep_model_loaded': True, 'max_new_tokens': 256, 'num_beams': 3, 'do_sample': False, 'output_mask_select': '', 'seed': 1}},
        '4': {'class_type': 'PreviewAny', 'inputs': {'source': ['3', 2]}},
    }


def describe(image, task='more_detailed_caption'):
    pid = call('/prompt', {'prompt': prompt(image, task)})['prompt_id']
    t0 = time.time()
    while True:
        h = call(f'/history/{pid}')
        if pid in h: break
        if time.time() - t0 > 1500: raise SystemExit('Timed out waiting for ComfyUI.')
        time.sleep(4)
    st = h[pid].get('status', {})
    if st.get('status_str') != 'success':
        raise SystemExit('ComfyUI reported a problem: ' + json.dumps(st.get('messages', st))[:1500])
    out = h[pid].get('outputs', {})
    texts = [t for node in out.values() for t in (node.get('text') or [])]
    return (texts[0] if texts else '').strip(), round(time.time() - t0, 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('video'); ap.add_argument('--every', type=float, default=2.0); ap.add_argument('--max', type=int, default=6)
    ap.add_argument('--input', default='ComfyUI/input'); ap.add_argument('--out', default='out')
    a = ap.parse_args()
    name = os.path.splitext(os.path.basename(a.video))[0]
    fs = frames(a.video, a.every, a.max, a.input)
    if not fs: raise SystemExit('Could not take any frames from the video.')
    res = []
    for i, f in enumerate(fs):
        text, secs = describe(f)
        print(f'[{i + 1}/{len(fs)}] {f} ({secs}s): {text}', flush=True)
        res.append({'frame': f, 'at_seconds': round(i * a.every, 1), 'description': text, 'seconds': secs})
    os.makedirs(a.out, exist_ok=True)
    json.dump({'video': os.path.basename(a.video), 'model': MODEL, 'frames': res}, open(os.path.join(a.out, f'understand-{name}.json'), 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    open(os.path.join(a.out, f'understand-{name}.txt'), 'w', encoding='utf-8').write('\n'.join(f"{r['at_seconds']}s  {r['description']}" for r in res) + '\n')
    print('Done.')


if __name__ == '__main__':
    main()
