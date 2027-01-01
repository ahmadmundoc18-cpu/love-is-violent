import json, sys, cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageOps
O = sys.argv[1]; ph = json.load(open(O + '/photos.json', encoding='utf8'))
OUT = {1, 38, 66, 176, 177, 178, 179, 182, 213, 214, 223, 281, 297, 312, 313, 345, 381, 382, 383, 384, 407, 451, 452, 473, 475, 498, 500, 509}
SHOT = {247, 248, 249, 250, 251, 252, 271, 272, 273, 276, 287, 288, 292, 293, 338, 339, 352, 353, 354, 389}
def faces(a):
    k = 640 / max(a.shape[:2]); s = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    d = cv2.FaceDetectorYN.create(O + '/models/face.onnx', '', (s.shape[1], s.shape[0]), .62, .3, 50); _, f = d.detect(s)
    H, W = s.shape[:2]; return [] if f is None else [[round(float(v), 4) for v in (b[0] / W, b[1] / H, b[2] / W, b[3] / H, b[14])] for b in f]
def one(r):
    if r['id'] in OUT: return None
    im = Image.open(r['path']); im.draft('RGB', (1500, 1500)); im = ImageOps.exif_transpose(im).convert('RGB')
    if r['id'] in SHOT:
        g = np.asarray(im.convert('L'), float).mean(1); H = len(g); on = g > 22; best = (0, 0); a = None
        for y in range(H + 1):
            if y < H and on[y]: a = y if a is None else a
            elif a is not None: best = max(best, (y - a, a)); a = None
        n, y = best; w = im.width; n = min(n, int(w * 4 / 3) + 2); c = int(n * (.2 if r['id'] == 389 else .03)); d = int(n * .125); im = im.crop((3, y + c, w - 3, y + n - d))
    im.thumbnail((1400, 1400), Image.LANCZOS); a = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    if r['id'] in SHOT:
        best = max(((sum(f[4] * (f[2] * f[3]) ** .25 for f in faces(b)), -k, k) for k, b in ((k, np.rot90(a, k).copy()) for k in range(4))), key=lambda t: t[:2]); k = 0 if r['id'] in (247, 248, 249, 250, 251, 252, 271, 272, 273, 288, 292, 352, 354, 389) else best[2]; a = np.rot90(a, k).copy()
    cv2.imwrite(f"{O}/pics/{r['id']:03d}.jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 91])
    return {'id': r['id'], 'w': a.shape[1], 'h': a.shape[0], 'date': r.get('date'), 'near': r.get('near'), 'clip': r.get('clip'), 'lum': r['lum'], 'sharp': r['sharp'], 'faces': faces(a)}
with ThreadPoolExecutor(6) as ex: rows = [x for x in ex.map(one, ph) if x]
json.dump(rows, open(O + '/pics.json', 'w', encoding='utf8'))
print(len(rows), 'photos kept;', sum(not r['faces'] for r in rows), 'without a face;', 'no face ids', [r['id'] for r in rows if not r['faces']])
T = [next(r for r in rows if r['id'] == i) for i in sorted(SHOT)]; im = Image.new('RGB', (10 * 190, 2 * 250))
for k, r in enumerate(T):
    t = Image.open(f"{O}/pics/{r['id']:03d}.jpg"); t.thumbnail((186, 246)); im.paste(t, (k % 10 * 190, k // 10 * 250))
im.save(O + '/shots.jpg')
