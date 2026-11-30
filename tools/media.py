"""The pool of pictures and clips a video is made from: the images uploaded with the job, the files of a Google Drive folder shared as "anyone with the link"
(pictures AND videos, in file-name order), or - only when there is nothing else - frames of the reference video.
Pictures are shrunk to 1920 px and turned upright; videos stay as they are (they are cut when the video is built). Nothing here leaves the runner except the small thumbnails."""
import base64, glob, json, os, re, shutil, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pawlib import sh
from scenes import natural_key

IMAGE_EXT = ('.jpg', '.jpeg', '.png', '.webp')
VIDEO_EXT = ('.mp4', '.mov', '.m4v', '.webm', '.mkv')
MAX_MEDIA = 60                   # the dashboard's plan holds at most 60 media
MAX_VIDEO_BYTES = 700_000_000    # a bigger file is skipped (and said so), not allowed to fill the runner's disk


def probe(path):
    """{duration, w, h} of a video (the picture size AFTER the phone's rotation flag), or None if it is not a readable video."""
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height:stream_side_data=rotation:stream_tags=rotate:format=duration', '-of', 'json', path], capture_output=True, text=True)
    if r.returncode:
        return None
    try:
        j = json.loads(r.stdout or '{}')
        st = (j.get('streams') or [{}])[0]
        w, h = int(st.get('width') or 0), int(st.get('height') or 0)
        rot = next((abs(int(float(d['rotation']))) for d in st.get('side_data_list') or [] if 'rotation' in d), None)
        if rot is None and (st.get('tags') or {}).get('rotate'):
            rot = abs(int(float(st['tags']['rotate'])))
        if rot in (90, 270):
            w, h = h, w
        dur = float((j.get('format') or {}).get('duration') or 0)
        return {'duration': round(dur, 2), 'w': w, 'h': h} if w and h and dur > 0 else None
    except (ValueError, KeyError, TypeError):
        return None


def normalize_image(src, dest):
    """Upright, at most 1920 px on the long side, as a JPEG. False if it is not a readable picture."""
    try:
        from PIL import Image, ImageOps
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im)
            im.thumbnail((1920, 1920))
            im.convert('RGB').save(dest, 'JPEG', quality=92)
            return im.size
    except Exception:
        return None


def data_url_to_file(u, dest):
    m = re.match(r'data:image/(jpeg|png|webp);base64,(.+)$', u or '')
    if not m:
        return False
    open(dest, 'wb').write(base64.b64decode(m.group(2)))
    return True


def _add(pool, name, path, kind, info):
    pool.append({'id': f'm{len(pool) + 1}', 'name': name, 'type': kind, 'path': path, 'duration': info.get('duration') if kind == 'video' else None, 'w': info.get('w'), 'h': info.get('h')})


def from_uploads(job, work, pool):
    d = f'{work}/pool'; os.makedirs(d, exist_ok=True)
    for i, u in enumerate(job.get('ref_images') or [], 1):
        raw, dest = f'{d}/raw-{i}', f'{d}/upload-{i:02d}.jpg'
        if data_url_to_file(u, raw):
            size = normalize_image(raw, dest)
            os.remove(raw)
            if size:
                _add(pool, f'upload-{i:02d}.jpg', dest, 'image', {'w': size[0], 'h': size[1]})


def from_folder(url, work, pool, say=print):
    """Read a Google Drive folder shared as "anyone with the link": its pictures and videos, in natural file-name order (2 before 10)."""
    raw = f'{work}/folder'; shutil.rmtree(raw, ignore_errors=True)
    r = subprocess.run(['gdown', '--folder', url, '-O', raw, '--remaining-ok', '--quiet'], capture_output=True, text=True, timeout=1800)
    files = [f for f in glob.glob(f'{raw}/**/*', recursive=True) if os.path.isfile(f) and f.lower().endswith(IMAGE_EXT + VIDEO_EXT)]
    if not files:
        raise RuntimeError('Could not read any pictures or clips from the Drive folder. Share it as "anyone with the link" and check it holds JPG, PNG, WebP or MP4/MOV files.')
    rel = lambda f: os.path.relpath(f, raw)
    names = [os.path.basename(f) for f in files]
    d = f'{work}/pool'; os.makedirs(d, exist_ok=True)
    skipped = []
    for f in sorted(files, key=lambda f: natural_key(rel(f))):
        if len(pool) >= MAX_MEDIA:
            skipped.append(os.path.basename(f) + ' (more than 60 files)'); continue
        name = os.path.basename(f) if names.count(os.path.basename(f)) == 1 else rel(f)
        if f.lower().endswith(IMAGE_EXT):
            dest = f'{d}/p{len(pool) + 1}.jpg'
            size = normalize_image(f, dest)
            if size: _add(pool, name, dest, 'image', {'w': size[0], 'h': size[1]})
            else: skipped.append(name + ' (not a readable picture)')
        else:
            if os.path.getsize(f) > MAX_VIDEO_BYTES:
                skipped.append(name + ' (over 700 MB)'); continue
            info = probe(f)
            if info: _add(pool, name, f, 'video', info)
            else: skipped.append(name + ' (not a readable video)')
    if skipped:
        say('Skipped: ' + ', '.join(skipped[:5]) + ('…' if len(skipped) > 5 else ''))


def from_reference_video(path, work, pool, count=8):
    """Only when the job gave no pictures at all: stills taken from the reference video, so the video has something to show."""
    d = f'{work}/pool'; os.makedirs(d, exist_ok=True)
    sh(['ffmpeg', '-v', 'error', '-y', '-i', path, '-vf', 'fps=1/6,scale=1080:-2', '-frames:v', str(count), f'{d}/frame-%02d.jpg'])
    for i, f in enumerate(sorted(glob.glob(f'{d}/frame-*.jpg')), 1):
        size = normalize_image(f, f)
        if size: _add(pool, f'frame-{i:02d}.jpg', f, 'image', {'w': size[0], 'h': size[1]})


def load_pool(job, work, download, say=print):
    """Everything the job offers to show: uploads first, then the folder (pictures and clips together). Falls back to frames of the reference video."""
    pool = []
    from_uploads(job, work, pool)
    if job.get('images_folder_url'):
        from_folder(job['images_folder_url'], work, pool, say)
    if not pool and job.get('ref_video_url'):
        download(job['ref_video_url'], f'{work}/refvideo.mp4')
        from_reference_video(f'{work}/refvideo.mp4', work, pool)
        say(f'No pictures given: used {len(pool)} frames of the reference video.')
    if not pool:
        raise RuntimeError('This job has no pictures or clips. Add reference images or a Google Drive folder (pictures and videos) so the video has something to show.')
    return pool


def thumbnails(pool, out_dir, width=240):
    """A small JPEG of each picture, and of a frame near the start of each clip: {media id: path}."""
    os.makedirs(out_dir, exist_ok=True)
    out = {}
    for m in pool:
        dest = f"{out_dir}/{m['id']}.jpg"
        try:
            if m['type'] == 'image':
                from PIL import Image
                with Image.open(m['path']) as im:
                    im.thumbnail((width, width * 2)); im.convert('RGB').save(dest, 'JPEG', quality=72)
            else:
                t = max(0.0, min(1.0, (m.get('duration') or 1) * 0.3))
                sh(['ffmpeg', '-v', 'error', '-y', '-ss', f'{t:.2f}', '-i', m['path'], '-frames:v', '1', '-vf', f'scale={width}:-2', '-q:v', '6', dest])
            if os.path.exists(dest):
                out[m['id']] = dest
        except Exception:
            pass
    return out


def b64(path):
    return base64.b64encode(open(path, 'rb').read()).decode()
