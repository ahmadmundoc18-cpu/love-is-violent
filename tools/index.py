import hashlib, json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageOps
import numpy as np
SRC, OUT = sys.argv[1], sys.argv[2]
Image.MAX_IMAGE_PIXELS = 2e8
files = sorted(os.path.join(d, f) for d, _, fs in os.walk(SRC) for f in fs)
def one(p):
    r = {'path': p, 'name': os.path.basename(p), 'size': os.path.getsize(p)}
    r['sha'] = hashlib.sha1(open(p, 'rb').read()).hexdigest()
    if p.lower().endswith(('.mov', '.mp4')):
        r['kind'] = 'clip'
        try:
            j = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-print_format', 'json', '-show_entries', 'format=duration:format_tags=creation_time,com.apple.quicktime.creationdate:stream=codec_type,codec_name,width,height,r_frame_rate', p], capture_output=True, text=True, timeout=30).stdout)
            v = next(s for s in j['streams'] if s['codec_type'] == 'video')
            r.update(w=v['width'], h=v['height'], codec=v['codec_name'], secs=float(j['format']['duration']), audio=any(s['codec_type'] == 'audio' for s in j['streams']))
            t = j['format'].get('tags', {}); r['date'] = t.get('com.apple.quicktime.creationdate') or t.get('creation_time')
        except Exception as e: r['error'] = str(e)[:100]
        return r
    r['kind'] = 'photo'
    try:
        im = Image.open(p); ex = im.getexif(); sub = ex.get_ifd(0x8769)
        r['date'] = sub.get(36867) or ex.get(306); r['gps'] = bool(ex.get_ifd(0x8825)); r['camera'] = str(ex.get(272) or '')[:30]
        im.draft('RGB', (1000, 1000)); im = ImageOps.exif_transpose(im).convert('RGB')
        full = Image.open(p); w, h = full.size; r['w'], r['h'] = (h, w) if ex.get(274) in (5, 6, 7, 8) else (w, h)
        g = np.asarray(im.convert('L').resize((9, 8), Image.LANCZOS), int); r['dh'] = ''.join('1' if b else '0' for b in (g[:, 1:] > g[:, :-1]).flatten())
        im.thumbnail((420, 420)); a = np.asarray(im.convert('L'), float); r['lum'] = round(a.mean(), 1)
        r['sharp'] = round(float((np.abs(np.diff(a, axis=0)).mean() + np.abs(np.diff(a, axis=1)).mean())), 2)
        r['thumb'] = r['sha'][:12] + '.jpg'; im.save(f"{OUT}/thumbs/{r['thumb']}", quality=82)
    except Exception as e: r['error'] = str(e)[:100]
    return r
with ThreadPoolExecutor(6) as ex: rows = list(ex.map(one, files))
json.dump(rows, open(f'{OUT}/index.json', 'w', encoding='utf8'), indent=0, ensure_ascii=False)
ph = [r for r in rows if r['kind'] == 'photo']; cl = [r for r in rows if r['kind'] == 'clip']
print('photos', len(ph), 'unique', len({r['sha'] for r in ph}), '| clips', len(cl), 'unique', len({r['sha'] for r in cl}), '| errors', [(r['name'], r['error']) for r in rows if 'error' in r][:8])
print('with location', sum(r.get('gps', False) for r in ph), '| with date', sum(bool(r.get('date')) for r in ph))
from collections import Counter
print('years', sorted(Counter(str(r.get('date'))[:4] for r in ph).items())); print('clip secs', sorted(Counter(round(r.get('secs', 0)) for r in cl).items()))
stem = {os.path.splitext(r['name'])[0].lower() for r in ph}; print('clips that are live photos', sum(os.path.splitext(r['name'])[0].lower() in stem for r in cl))
print('sizes', Counter((r['w'], r['h']) for r in ph if 'w' in r).most_common(8))
