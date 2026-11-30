#!/usr/bin/env python3
"""Write the first draft of a script with a free open-source model (Qwen3-8B, Apache-2.0) running right here on the runner: nothing is sent to any AI company.
PAW gives the run a prompt (the topic, the team's notes, the closest old scripts); the draft goes back to PAW for the team to read and approve.

  python tools/draft.py --job <id> --token <token> --paw <url>        (started by the workflow "Draft a script")
  python tools/draft.py --selftest prompt.json --out draft.txt        (try the model on a prompt file)
"""
import argparse, json, os, sys, urllib.request, urllib.error
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pawlib import progress

REPO, FILE = os.environ.get('DRAFT_MODEL_REPO', 'Qwen/Qwen3-8B-GGUF'), os.environ.get('DRAFT_MODEL_FILE', 'Qwen3-8B-Q4_K_M.gguf')


def post(paw, path, body, timeout=120):
    req = urllib.request.Request(paw.rstrip('/') + path, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'}, method='POST')
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r: return json.load(r).get('data')
    except urllib.error.HTTPError as e:
        try: msg = json.load(e).get('error', {}).get('message')
        except Exception: msg = None
        raise RuntimeError(msg or f'PAW answered {e.code} for {path}')


def apply_fixes(text, fixes):
    for line in (fixes or '').split('\n'):
        i = line.find('=')
        if i < 1: continue
        a, b = line[:i].strip(), line[i + 1:].strip()
        if a: text = text.replace(a, b)
    return text


def assemble(c):
    """The prompt from PAW's pieces. For Gujarati and Hindi the old scripts are first translated to English (the model reads and writes English)."""
    ex = c.get('examples') or []
    if c.get('translate_to') and ex:
        src = c['translate_to']
        ex = [{'title': e.get('title'), 'body': translate(e['body'], 'en', src)} for e in ex]
    head = ''
    if ex:
        head = 'Past scripts from this series. Match their voice, rhythm and structure (do not copy their facts):\n\n' + '\n\n'.join(f"--- Example {n + 1}" + (f": {e['title']}" if e.get('title') else '') + '\n' + e['body'] for n, e in enumerate(ex)) + '\n\n'
    return {'system': c['system'], 'user': head + c['brief']}


def finish(c, text):
    text = text.split('</think>')[-1].strip()
    if c.get('translate_to'): text = translate(text, c['translate_to'], 'en')
    return apply_fixes(text, c.get('fixes'))


def write(prompt):
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama
    llm = Llama(model_path=hf_hub_download(REPO, FILE), n_ctx=4096, n_threads=os.cpu_count() or 4, verbose=False)
    out = llm.create_chat_completion(
        messages=[{'role': 'system', 'content': prompt['system']}, {'role': 'user', 'content': prompt['user'] + ' /no_think'}],
        max_tokens=1200, temperature=0.7, top_p=0.9)
    return out['choices'][0]['message']['content']


NLLB = 'facebook/nllb-200-distilled-600M'
CODES = {'gu': 'guj_Gujr', 'hi': 'hin_Deva', 'en': 'eng_Latn'}
_nllb = {}


def translate(text, to, src='en'):
    """Between English, Gujarati and Hindi with NLLB-200, one sentence at a time so nothing is skipped; paragraphs are kept."""
    import re
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    if 'm' not in _nllb: _nllb['m'] = AutoModelForSeq2SeqLM.from_pretrained(NLLB)
    mdl = _nllb['m']; tok = AutoTokenizer.from_pretrained(NLLB, src_lang=CODES[src])
    def one(sent):
        plain = sent.replace('*', '')
        inp = tok(plain, return_tensors='pt', truncation=True, max_length=200)
        out = tok.batch_decode(mdl.generate(**inp, forced_bos_token_id=tok.convert_tokens_to_ids(CODES[to]), max_new_tokens=200, num_beams=4), skip_special_tokens=True)[0]
        return out
    paras = [p for p in re.split(r'\n\s*\n', text.strip()) if p.strip()]
    return '\n\n'.join(' '.join(one(s) for s in re.split(r'(?<=[.!?])\s+', p.strip()) if s) for p in paras)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--job'); ap.add_argument('--token'); ap.add_argument('--paw'); ap.add_argument('--selftest'); ap.add_argument('--out', default='draft.txt')
    a = ap.parse_args()
    if a.selftest:
        c = json.load(open(a.selftest, encoding='utf-8')); prompt = assemble(c)
        open(a.out + '.prompt', 'w', encoding='utf-8').write(prompt['user'])
        raw = write(prompt); open(a.out + '.en', 'w', encoding='utf-8').write(raw)
        text = finish(c, raw); open(a.out, 'w', encoding='utf-8').write(text); print(f'Wrote {len(text)} characters.'); return
    try:
        c = post(a.paw, '/api/labs/runner/claim', {'job_id': a.job, 'token': a.token})
        if c.get('mode') != 'draft': raise RuntimeError('This job is not waiting for a draft.')
        progress(a.paw, a.job, a.token, f"Prompt received ({c.get('examples_used', 0)} old scripts used). Writing the draft")
        text = finish(c, write(assemble(c)))
        post(a.paw, '/api/labs/runner/draft', {'job_id': a.job, 'token': a.token, 'ok': True, 'script': text})
        print('Draft sent.')
    except Exception as e:
        msg = str(e)[:280]; print('FAILED:', msg, file=sys.stderr)
        try: post(a.paw, '/api/labs/runner/draft', {'job_id': a.job, 'token': a.token, 'ok': False, 'error': msg})
        except Exception as e2: print('Could not report the failure:', e2, file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
