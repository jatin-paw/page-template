#!/usr/bin/env python3
"""Write the first draft of a script with a free open-source model (Qwen3-4B, Apache-2.0) running right here on the runner: nothing is sent to any AI company.
PAW gives the run a prompt (the topic, the team's notes, the closest old scripts); the draft goes back to PAW for the team to read and approve.

  python tools/draft.py --job <id> --token <token> --paw <url>        (started by the workflow "Draft a script")
  python tools/draft.py --selftest prompt.json --out draft.txt        (try the model on a prompt file)
"""
import argparse, json, os, sys, urllib.request, urllib.error

REPO, FILE = os.environ.get('DRAFT_MODEL_REPO', 'Qwen/Qwen3-4B-GGUF'), os.environ.get('DRAFT_MODEL_FILE', 'Qwen3-4B-Q4_K_M.gguf')


def post(paw, path, body, timeout=120):
    req = urllib.request.Request(paw.rstrip('/') + path, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'}, method='POST')
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r: return json.load(r).get('data')
    except urllib.error.HTTPError as e:
        try: msg = json.load(e).get('error', {}).get('message')
        except Exception: msg = None
        raise RuntimeError(msg or f'PAW answered {e.code} for {path}')


def write(prompt):
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama
    llm = Llama(model_path=hf_hub_download(REPO, FILE), n_ctx=4096, n_threads=os.cpu_count() or 4, verbose=False)
    out = llm.create_chat_completion(
        messages=[{'role': 'system', 'content': prompt['system']}, {'role': 'user', 'content': prompt['user'] + ' /no_think'}],
        max_tokens=1200, temperature=0.7, top_p=0.9)
    return out['choices'][0]['message']['content']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--job'); ap.add_argument('--token'); ap.add_argument('--paw'); ap.add_argument('--selftest'); ap.add_argument('--out', default='draft.txt')
    a = ap.parse_args()
    if a.selftest:
        text = write(json.load(open(a.selftest, encoding='utf-8')))
        open(a.out, 'w', encoding='utf-8').write(text); print(f'Wrote {len(text)} characters.'); return
    try:
        c = post(a.paw, '/api/labs/runner/claim', {'job_id': a.job, 'token': a.token})
        if c.get('mode') != 'draft': raise RuntimeError('This job is not waiting for a draft.')
        print(f"Prompt received ({c.get('examples_used', 0)} old scripts used). Writing…", flush=True)
        text = write(c['prompt'])
        post(a.paw, '/api/labs/runner/draft', {'job_id': a.job, 'token': a.token, 'ok': True, 'script': text})
        print('Draft sent.')
    except Exception as e:
        msg = str(e)[:280]; print('FAILED:', msg, file=sys.stderr)
        try: post(a.paw, '/api/labs/runner/draft', {'job_id': a.job, 'token': a.token, 'ok': False, 'error': msg})
        except Exception as e2: print('Could not report the failure:', e2, file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
