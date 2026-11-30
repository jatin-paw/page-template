#!/usr/bin/env python3
"""Make one video for a PAW Content Labs job, and put it in Google Drive. Started by the workflow "Make a video from a PAW job".

Nothing about the video is stored in this (public) repository: the script, pictures, logo and voice-over are fetched from PAW with the one-time token this run
was started with, kept only on the runner, and the finished video goes straight to Drive through PAW. The text of the script is never printed.

  python tools/job.py --job <id> --token <token> --paw https://your-paw-address [--mode plan|build]

  plan   makes the PLAN for the team to check before the expensive part: the voice, one scene per sentence, and the pictures and clips (a small preview of each).
  build  makes the video. With an approved plan it follows the plan exactly (same voice, same pictures and clips, speeds and start points); without one the
         pictures and clips are put on the scenes in sequence.
"""
import argparse, base64, json, os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from speak import sentences
import subs, media, mix
import scenes as sc
from pawlib import progress, post, sh, download, upload_file   # the same sentence splitting the voice uses, so card boundaries line up

W = os.environ.get('JOB_DIR', 'job')
VOICES = {'gu': 'gu-IN-DhwaniNeural', 'hi': 'hi-IN-SwaraNeural', 'en': 'en-IN-NeerjaNeural'}


def language_of(job):
    lang = job.get('language') or 'auto'
    if lang != 'auto': return lang
    t = job.get('script') or ''
    if re.search('[઀-૿]', t): return 'gu'
    if re.search('[ऀ-ॿ]', t): return 'hi'
    return 'en'


def fill(text, v):
    ep = f"{int(v['episode']):02d}" if v.get('episode') else ''
    m = {'city': v.get('city') or '', 'series': v.get('series') or '', 'episode': ep, 'handle': v.get('handle') or '', 'page': v.get('page') or ''}
    return re.sub(r'\{(city|series|episode|handle|page)\}', lambda x: m[x.group(1)], text or '')


def compose(script, fmt, v):
    """The spoken script in the series format: the HOOK (first sentences), then the INTRO card text, the story, and the FOLLOW card text.
    Returns (script text, [kind of each sentence], card texts). Paragraph breaks are kept so the pauses stay natural."""
    sents = sentences(script)
    nh = max(0, min(int(fmt.get('hookSentences', 0) or 0), len(sents)))
    def para(items):                      # sentences back into paragraphs (a long pause ends one)
        out, cur = [], []
        for t, pause in items:
            cur.append(t)
            if pause >= 0.6: out.append(' '.join(cur)); cur = []
        return out + ([' '.join(cur)] if cur else [])
    parts, kinds, cards = [], [], {}
    def add(text, kind):
        sn = sentences(text)
        parts.append(text); kinds.extend([kind] * len(sn))
    if nh: add(' '.join(t for t, _ in sents[:nh]), 'hook')
    intro = fill((fmt.get('intro') or {}).get('text', ''), v) if (fmt.get('intro') or {}).get('on') else ''
    if intro.strip():
        cards['intro'] = intro
        add(' '.join(intro.split('\n')), 'intro')
    for p in para(sents[nh:]): add(p, 'story')
    outro = fill((fmt.get('outro') or {}).get('text', ''), v) if (fmt.get('outro') or {}).get('on') else ''
    if outro.strip():
        cards['outro'] = outro
        add(' '.join(outro.split('\n')), 'outro')
    return '\n\n'.join(parts), kinds, cards


def make_voice(job, page, fmt, lang):
    """The voice and the timing of every sentence. A voice-over is the team's own recording (Whisper reads it); otherwise the script is spoken.
    Returns (voice file, manifest, card texts)."""
    os.makedirs(f'{W}/out', exist_ok=True)
    if job['kind'] == 'voiceover':
        download(job['voiceover_url'], f'{W}/voice_in')
        sh([sys.executable, f'{HERE}/transcribe.py', f'{W}/voice_in', '--lang', lang if lang in ('hi', 'gu', 'en') else 'auto', '--out', f'{W}/out'])
        return f'{W}/voice_in', json.load(open(f'{W}/out/voice_in.json', encoding='utf-8')), {}
    script = (job.get('script') or '').strip()
    if len(script) < 20: raise RuntimeError('The job has no approved script.')
    voice = job.get('voice') or VOICES.get(lang, VOICES['en'])
    vals = {'city': page.get('city'), 'series': page.get('series_name'), 'episode': job.get('episode'), 'handle': page.get('follow_handle'), 'page': page.get('name')}
    text, kinds, cards = compose(script, fmt, vals)
    open(f'{W}/script.txt', 'w', encoding='utf-8').write(f'#voice: {voice}\n{text}\n')
    sh([sys.executable, f'{HERE}/speak.py', f'{W}/script.txt', '--engine', job.get('engine') or 'edge', '--out', f'{W}/out'])
    m = json.load(open(f'{W}/out/script.json', encoding='utf-8'))
    for sent, kd in zip(m['sentences'], kinds): sent['kind'] = kd       # which sentences belong to the hook / intro / follow card
    return f'{W}/out/script.wav', m, cards


def audio_seconds(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', path], capture_output=True, text=True)
    try: return float(r.stdout.strip())
    except ValueError: return 0.0


def voice_preview(wav, dest):
    """The voice as a small mp3 the dashboard can play (and the build can reuse, so what the team heard is what gets built). The bitrate follows the length so it stays
    under about 1 MB. Returns False if even the lowest quality would not fit."""
    secs = max(1.0, audio_seconds(wav))
    kbps = int(min(96, max(16, 1_000_000 * 8 / 1000 / secs)))
    sh(['ffmpeg', '-v', 'error', '-y', '-i', wav, '-ac', '1', '-ar', '24000', '-codec:a', 'libmp3lame', '-b:a', f'{kbps}k', dest])
    return os.path.getsize(dest) * 4 / 3 < 1_350_000


def plan_media(pool):
    return [{k: m[k] for k in ('id', 'name', 'type', 'duration', 'w', 'h')} for m in pool]


def say_to(a):
    return lambda msg: progress(a.paw, a.job, a.token, msg)


def counts(pool):
    v = sum(1 for m in pool if m['type'] == 'video')
    return f'{len(pool) - v} pictures, {v} clips'


def plan_mode(a, c, say):
    """The plan: pool of pictures and clips + the voice + one scene per sentence with media put on it in sequence. The team edits it on the scene board."""
    job, page, env = c['job'], c['page'], c['environment']
    lang = language_of(job)
    pool = media.load_pool(job, W, download, say)
    say(f'Media found: {counts(pool)}')
    voice_file, m, cards = make_voice(job, page, env.get('format') or {}, lang)
    say('Voice ready')
    scenes = sc.auto_assign(sc.scene_list(m, cards), pool)
    thumbs = media.thumbnails(pool, f'{W}/thumbs')
    assets = [{'key': f'thumb:{k}', 'mime': 'image/jpeg', 'data': media.b64(p)} for k, p in thumbs.items()]
    if voice_preview(voice_file, f'{W}/voice.mp3'):
        assets.append({'key': 'voice', 'mime': 'audio/mpeg', 'data': media.b64(f'{W}/voice.mp3')})
    else:
        say('The voice is too long to keep a preview; the build will make it again')
    plan = {'version': 1, 'media': plan_media(pool), 'scenes': scenes, 'total_seconds': round(sum(s['seconds'] for s in scenes), 2), 'manifest': m, 'cards': cards}
    post(a.paw, '/api/labs/runner/plan', {'job_id': a.job, 'token': a.token, 'plan': plan, 'assets': assets}, timeout=300)
    print(f'Plan handed in: {len(scenes)} scenes, {len(pool)} media, {len(assets)} previews.')


def voice_for_build(a, c, say, job, page, env, lang):
    """The voice and manifest for the build. With a plan: the exact voice the team heard (or their own recording), timed as planned. Else it is made now.
    Returns (voice file, manifest, cards, scenes or None)."""
    plan, v = c.get('plan'), c.get('voice')
    if not plan:
        return (*make_voice(job, page, env.get('format') or {}, lang), None)
    m, cards = plan.get('manifest') or {}, plan.get('cards') or {}
    total = float(plan.get('total_seconds') or 0)
    if job['kind'] == 'voiceover':
        download(job['voiceover_url'], f'{W}/voice_in')
        if abs(audio_seconds(f'{W}/voice_in') - total) <= 1.5: return f'{W}/voice_in', m, cards, plan['scenes']
        raise RuntimeError('The voice-over recording changed since the plan was made. Make the plan again.')
    if v and v.get('data'):
        path = f'{W}/voice_plan.mp3'; open(path, 'wb').write(base64.b64decode(v['data']))
        if abs(audio_seconds(path) - total) <= 1.5:
            say('Using the voice the team approved')
            return path, m, cards, plan['scenes']
    say('Making the voice again (the approved preview was not kept)')
    voice_file, m2, cards2 = make_voice(job, page, env.get('format') or {}, lang)
    return voice_file, m2, cards2, sc.merge_edits(sc.scene_list(m2, cards2), plan['scenes'])


def build_mode(a, c, say):
    job, page, env = c['job'], c['page'], c['environment']
    pal = env.get('palette', {}); fmt = env.get('format') or {}; lang = language_of(job); opts = job.get('options') or {}
    size = job.get('size') or '1080x1920'; w, h = (int(x) for x in size.split('x'))
    pool = media.load_pool(job, W, download, say)
    say(f"Media found: {counts(pool)}" + (' (following the approved plan)' if c.get('plan') else ''))
    logo = f'{W}/logo.png' if media.data_url_to_file(page.get('logo') or '', f'{W}/logo.png') else None
    voice_file, m, cards, scenes = voice_for_build(a, c, say, job, page, env, lang)
    if scenes is None:
        scenes = sc.auto_assign(sc.scene_list(m, cards), pool); found = {x['id']: x for x in pool}
    else:
        found = sc.match_media((c['plan'] or {}).get('media') or [], pool)
        if not all(s['kind'] in sc.CARD or s.get('media') in found for s in scenes):
            raise RuntimeError('The script no longer matches the plan (a scene has no picture or clip). Make the plan again.')
    say('Voice ready')
    json.dump(sc.build_list(scenes, found, cards), open(f'{W}/build.json', 'w', encoding='utf-8'), ensure_ascii=False)
    json.dump(m, open(f'{W}/out/job.json', 'w', encoding='utf-8'), ensure_ascii=False)
    audio = voice_file                                      # the soundtrack: the voice alone, or the voice with the music bed and the effects the job (or its environment) asks for
    if mix.wanted(c.get('sound')):
        say('Mixing the soundtrack')
        audio = mix.mix(voice_file, scenes, c['sound'], W, download, say) or voice_file
    cmd = [sys.executable, f'{HERE}/render.py', '--voice', audio, '--scenes', f'{W}/build.json', '--out', f'{W}/out/video.mp4', '--size', size,
           '--accent', pal.get('accent', ''), '--panel', pal.get('panel', ''), '--text', pal.get('text', ''), '--highlight', pal.get('highlight', ''),
           '--card', pal.get('card', ''), '--card-text', pal.get('cardText', ''), '--cap-size', (fmt.get('caption') or {}).get('size', 'medium')]
    if opts.get('subtitles') == 'off':
        cmd += ['--captions', 'off']
    elif opts.get('subtitles') == 'classic':          # outlined subtitles at the bottom instead of the caption bar, burned in by libass
        open(f'{W}/sub.ass', 'w', encoding='utf-8').write(subs.ass(subs.lines_from_manifest(m), w, h, 'classic'))
        cmd += ['--captions', 'off', '--ass', f'{W}/sub.ass', '--fontsdir', os.environ.get('FONTS_DIR') or os.environ.get('FONT_DIR') or '']
    if (fmt.get('badge') or {}).get('on'):
        badge = fill(fmt['badge'].get('text', ''), {'episode': job.get('episode')})
        if badge.strip() and '{' not in badge and job.get('episode'): cmd += ['--badge', badge]
    if logo: cmd += ['--logo', logo]
    else: cmd += ['--brand', page.get('name', '')]
    say('Rendering the video')
    sh(cmd)
    nbytes = os.path.getsize(f'{W}/out/video.mp4'); say(f'Video made ({nbytes / 1e6:.1f} MB). Uploading to Drive')

    outputs = [(f'{W}/out/video.mp4', 'video.mp4', 'video/mp4')]
    if opts.get('srt'):                                   # the subtitles also as a file (.srt), timed like the video
        open(f'{W}/out/video.srt', 'w', encoding='utf-8').write(subs.srt(subs.lines_from_manifest(m)))
        outputs.append((f'{W}/out/video.srt', 'subtitles.srt', 'application/x-subrip'))
    sent = [{'id': upload_file(a.paw, a.job, a.token, path, name, mime), 'name': name} for path, name, mime in outputs]
    post(a.paw, '/api/labs/runner/finish', {'job_id': a.job, 'token': a.token, 'ok': True, 'files': sent})
    print('Done: saved to Drive.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--job', required=True); ap.add_argument('--token', required=True); ap.add_argument('--paw', required=True); ap.add_argument('--mode', choices=['build', 'plan'], default='build')
    a = ap.parse_args()
    shutil.rmtree(W, ignore_errors=True); os.makedirs(f'{W}/out')
    say = say_to(a)
    try:
        c = post(a.paw, '/api/labs/runner/claim', {'job_id': a.job, 'token': a.token})
        say(f"Job claimed ({c['job']['kind']}, {language_of(c['job'])}, {a.mode})")
        (plan_mode if a.mode == 'plan' else build_mode)(a, c, say)
    except Exception as e:
        msg = str(e)[:280]
        print('FAILED:', msg, file=sys.stderr)
        try: post(a.paw, '/api/labs/runner/finish', {'job_id': a.job, 'token': a.token, 'ok': False, 'error': msg})
        except Exception as e2: print('Could not report the failure:', e2, file=sys.stderr)
        sys.exit(1)
    finally:
        shutil.rmtree(W, ignore_errors=True)       # nothing about the video stays on the runner


if __name__ == '__main__':
    main()
