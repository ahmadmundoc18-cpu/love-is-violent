"""Cuts stamps, cards and labels out of the grey or black table they were photographed on. python museum.py <folder> <out>"""
import sys, glob, os
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

BOX = {  # part of the scan that holds the piece, as fractions
    'postcard-arizona': (.02, .03, .98, .7), 'postcard-desert': (.02, .03, .99, .68), 'postcard-japan-fuji': (.2, .05, .78, .95), 'postcard-japan-moon': (.215, .05, .76, .95), 'postcard-japan-cherry': (.06, .07, .95, .93),
    'postcard-yokohama': (.06, .08, .95, .92), 'postcard-woolworth': (.14, .02, .86, .95), 'stamp-persia': (.2, .15, .8, .6), 'label-cigar': (.1, .08, .9, .86), 'postcard-lovers-pink': (.02, .035, .98, .965)}
FIXED = ('postcard-goodbye', 'postcard-japan', 'postcard-yokohama', 'postcard-sailing', 'postcard-river', 'postcard-eiffel', 'valentine-', 'cover-hongkong', 'cover-pony', 'cover-airmail', 'label-sweet', 'label-dan', 'label-cigar', 'card-flamingos', 'greeting', 'postcards-love')


def cut(job):
    f, out = job; n = os.path.basename(f)[:-4]; a = cv2.imread(f); h, w = a.shape[:2]; b = next((v for k, v in BOX.items() if n.startswith(k)), None)
    if b: a = a[int(b[1] * h):int(b[3] * h), int(b[0] * w):int(b[2] * w)]
    k = 1500 / max(a.shape[:2]); a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else a; h, w = a.shape[:2]
    lab = cv2.cvtColor(a, cv2.COLOR_BGR2LAB).astype(np.float32); c = np.concatenate([lab[:8].reshape(-1, 3), lab[-8:].reshape(-1, 3), lab[:, :8].reshape(-1, 3), lab[:, -8:].reshape(-1, 3)]); bg = np.median(c, 0); d = np.linalg.norm((lab - bg) * (.8, 1, 1), axis=2)
    thr = 46 if n.startswith('stamp') else 20; m = (d > thr).astype(np.uint8); free = np.zeros((h + 2, w + 2), np.uint8); keep = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); pad = cv2.copyMakeBorder(keep, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0); ff = np.zeros((h + 4, w + 4), np.uint8); cv2.floodFill(pad, ff, (0, 0), 2); m = (pad[1:-1, 1:-1] != 2).astype(np.uint8)
    cnt, lb, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4); ok = cnt > 1
    if ok: i = 1 + int(np.argmax(st[1:, 4])); x, y, ww, hh, ar = st[i]; ok = ar > .35 * h * w and ar > (.4 if 'chic' in n else .8) * ww * hh
    if n.startswith(FIXED) or not ok:
        if ok and not b: a = a[y:y + hh, x:x + ww]
        g = 4; a = a[g:-g, g:-g]; al = np.full(a.shape[:2], 255, np.uint8); how = 'rect'
    else: m = (lb == i).astype(np.uint8) * 255; m = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=2 if n.startswith('stamp') else 3); al = cv2.GaussianBlur(m, (0, 0), 1.)[y:y + hh, x:x + ww]; a = a[y:y + hh, x:x + ww]; how = 'cut'
    k = 1100 / max(a.shape[:2])
    if k < 1: a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); al = cv2.resize(al, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(out, n + '.webp'), np.dstack([a, al]), [cv2.IMWRITE_WEBP_QUALITY, 90]); return n, how, a.shape[:2]


if __name__ == '__main__':
    with ThreadPoolExecutor(4) as ex:
        for r in ex.map(cut, [(f, sys.argv[2]) for f in sorted(glob.glob(sys.argv[1] + '/*.jpg'))]): print(*r, end=' | ')
