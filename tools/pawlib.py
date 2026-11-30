"""What every engine tool shares: talking to PAW (claim, progress, upload, finish). Standard library only."""
import json, os, re, subprocess, urllib.request, urllib.error


def post(paw, path, body, timeout=120):
    req = urllib.request.Request(paw.rstrip('/') + path, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'}, method='POST')
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r).get('data')
    except urllib.error.HTTPError as e:
        try: msg = json.load(e).get('error', {}).get('message')
        except Exception: msg = None
        raise RuntimeError(msg or f'PAW answered {e.code} for {path}')


def run_url():
    """The address of this GitHub run, so the dashboard can link to it."""
    s, r, i = os.environ.get('GITHUB_SERVER_URL'), os.environ.get('GITHUB_REPOSITORY'), os.environ.get('GITHUB_RUN_ID')
    return f'{s}/{r}/actions/runs/{i}' if s and r and i else None


def progress(paw, job_id, token, msg):
    """Tell the dashboard what is happening. Never stops the work if it cannot be delivered."""
    try:
        post(paw, '/api/labs/runner/progress', {'job_id': job_id, 'token': token, 'msg': msg, **({'run_url': run_url()} if run_url() else {})}, timeout=20)
    except Exception:
        pass
    print(f'[progress] {msg}', flush=True)


def upload_file(paw, job_id, token, path, name, mime):
    """Send one finished file to Google Drive through PAW; returns the Drive file id."""
    up = post(paw, '/api/labs/runner/upload', {'job_id': job_id, 'token': token, 'size': os.path.getsize(path), 'name': name, 'mime': mime})
    with open(path, 'rb') as f:
        req = urllib.request.Request(up['uploadUrl'], data=f.read(), headers={'Content-Type': mime}, method='PUT')
    with urllib.request.urlopen(req, timeout=900) as r:
        fid = json.load(r).get('id')
    if not fid:
        raise RuntimeError('Google Drive did not return the file.')
    return fid


def sh(cmd, **kw):
    """Run a command; on failure raise with the tail of its message (never the whole output: it may hold the script)."""
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        raise RuntimeError(f"{os.path.basename(cmd[0])} failed: {(r.stderr or r.stdout)[-400:]}")
    return r


def drive_id(url):
    m = re.search(r'/d/([A-Za-z0-9_-]+)', url or '') or re.search(r'[?&]id=([A-Za-z0-9_-]+)', url or '')
    return m.group(1) if m else None


def download(url, dest):
    """A Google Drive share link ("anyone with the link") or a direct https link to a file."""
    i = drive_id(url)
    target = f'https://drive.google.com/uc?export=download&confirm=t&id={i}' if i else url
    try:
        sh(['curl', '-fsSL', '--max-time', '600', '-o', dest, target])
    except RuntimeError:
        raise RuntimeError('Could not download the link. Check that it points to a file and is shared as "anyone with the link".')
    if os.path.getsize(dest) < 1000:
        raise RuntimeError('The link did not give a file. Is it shared as "anyone with the link"?')
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', dest], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError('The link did not give a readable audio or video file. Is it shared as "anyone with the link"?')
