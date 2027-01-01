"""Builds the pages of the film and renders them.

    python film.py still 5 3.5 end    page 5, three and a half seconds in and at its end, as PNGs
    python film.py board              the finished state of every page on one sheet
    python film.py render film.mp4    the whole film with the song
"""
import json, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
import paper as P
from paper import S, px, rng_of

W, H, FPS = 1920, 1080, 30
HERE = Path(__file__).resolve().parent
if not (HERE / 'private' / 'where.json').exists(): raise SystemExit('The photos are not part of this repository. Make a folder named private, copy where.example.json to private/where.json and fill in your own folders.')
CFG = json.loads((HERE / 'private' / 'where.json').read_text(encoding='utf8'))   # folders with the photos, the song and a place to work
LOVE, WORK = Path(CFG['photos']), Path(CFG['work'])
PICS = {r['id']: r for r in json.loads((LOVE / 'pics.json').read_text())}
BEATS = json.loads((LOVE / 'beats.json').read_text())['beats']
DATE = lambda i: (PICS[i].get('date') or '')[:10].replace(':', ' ').split()
END = 198.13   # the song ends here; the picture fades just before
MONTH = ['', 'jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']


def beat(n):
    """Time of beat n; n may be a fraction."""
    i = int(np.floor(n)); f = n - i
    if i < 0: return max(0., BEATS[0] + n * .5)
    if i + 1 >= len(BEATS): return BEATS[-1] + (n - len(BEATS) + 1) * .5
    return BEATS[i] * (1 - f) + BEATS[i + 1] * f


def photo(i):
    return cv2.cvtColor(cv2.imread(str(LOVE / 'pics' / f'{i:03d}.jpg')), cv2.COLOR_BGR2RGB)


def face_focus(i):
    f = PICS[i]['faces']
    if not f: return (.5, .48)
    a = np.array(f); k = a[:, 2] * a[:, 3]; return float(((a[:, 0] + a[:, 2] / 2) * k).sum() / k.sum()), float(((a[:, 1] + a[:, 3] * .5) * k).sum() / k.sum())


def cropped(i, w, h, zoom=1., focus=None, im=None):
    """A photo cut to w x h around its faces, and where the faces ended up (0..1)."""
    im = photo(i) if im is None else im; ih, iw = im.shape[:2]; f = focus or face_focus(i); k = max(w / iw, h / ih) * zoom; cw, ch = w / k, h / k
    x, y = min(max(0, f[0] * iw - cw / 2), iw - cw), min(max(0, f[1] * ih - ch / 2), ih - ch)
    faces = [((a * iw - x) / cw, (b * ih - y) / ch, c * iw / cw, d * ih / ch) for a, b, c, d, _ in PICS[i]['faces']]
    return P.crop(im, w, h, f, zoom), faces


def cut_out(i, h, seed, look='warm', model='human', part=None, **kw):
    """The people of photo i cut out, h film pixels tall. part: (x0, y0, x1, y1) of the photo to keep."""
    im = photo(i); f = WORK / 'cut' / f'{i:03d}-{model}.png'; m = cv2.imread(str(f), 0)
    if m is None: raise SystemExit(f'no cut-out yet for {i} ({model})')
    if part: y = slice(int(part[1] * im.shape[0]), int(part[3] * im.shape[0])); x = slice(int(part[0] * im.shape[1]), int(part[2] * im.shape[1])); im, m = im[y, x], m[y, x]
    w = h * im.shape[1] / im.shape[0]; a = P.crop(im, w, h); m = cv2.resize(m, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
    a = P.dots(a, *look[5:].split(','), 5.5, seed) if look.startswith('dots:') else P.grade(a, look)
    return P.scissors(a, np.clip(m, 0, 1), seed, **kw)


_art = {}
def art(name, h=None, w=None, box=None, turn=0):
    """A museum scan, cropped to box (0..1) and sized in film pixels."""
    key = (name, h, w, box, turn)
    if key in _art: return _art[key]
    hits = sorted((HERE / 'art').rglob(name + '.*')); im = cv2.cvtColor(cv2.imread(str(hits[0])), cv2.COLOR_BGR2RGB)
    if turn: im = np.rot90(im, turn).copy()
    if box: im = im[int(box[1] * im.shape[0]):int(box[3] * im.shape[0]), int(box[0] * im.shape[1]):int(box[2] * im.shape[1])]
    if h and not w: w = h * im.shape[1] / im.shape[0]
    if w and not h: h = w * im.shape[0] / im.shape[1]
    _art[key] = P.crop(im, w, h) if h else im; return _art[key]


def ink_cut(name, h, seed, border=10, color='white', ink=None, box=None, turn=0, eps=2.4, thresh=.6, fill=True):
    """An engraving on light paper, cut out round its outline."""
    im = art(name, h, box=box, turn=turn); g = im.astype(np.float32) @ np.array([.3, .59, .11], np.float32) / 255; bg = np.median(np.concatenate([g[:6].ravel(), g[-6:].ravel(), g[:, :6].ravel(), g[:, -6:].ravel()]))
    d = (g < bg * (thresh + .2)).astype(np.uint8); d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)); d = cv2.morphologyEx(d, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px(15),) * 2)); cs, _ = cv2.findContours(d, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); m = np.zeros(g.shape, np.uint8); big = max(cv2.contourArea(c) for c in cs)
    cv2.drawContours(m, [c for c in cs if cv2.contourArea(c) > big * .03], -1, 1, -1)
    if ink:
        k = np.clip((bg - g) / bg * 1.35, 0, 1)[..., None]; im = np.clip(np.array(P.PAPER[color], np.float32) * (1 - k) + np.array(P.INK[ink], np.float32) * k, 0, 255).astype(np.uint8)
    return P.scissors(im, m.astype(np.float32), seed, border, color, eps)


# ---- a page ------------------------------------------------------------------------------

class Page:
    G = 12   # the layout works on a coarse grid, one cell is G film pixels

    def __init__(self, n, b0, b1, ground='kraft', seed=None):
        self.n, self.b0, self.b1, self.seed = n, b0, b1, seed or n * 101; self.t0, self.t1 = (beat(b0) if b0 is not None else 0.), beat(b1); self.rng = rng_of('page', self.seed)
        self.ground, self.things, self.cam, self.cuts, self.blinds, self.tint = ground, [], ((960, 540, 1.0), (960, 540, 1.05)), [], 0., None
        gh, gw = H // self.G, W // self.G; self.guard, self.faces, self.cover = np.zeros((gh, gw), np.float32), np.zeros((gh, gw), np.float32), np.zeros((gh, gw), np.float32)

    def at(self, b):
        return self.t0 if b is None or b < 0 else beat((self.b0 or 0) + b)

    def put(self, make, x, y, deg=0, at=None, flip=False, size=1., mode='over', live=None, z=0, until=None):
        """make: a Sprite, or a function giving one for each step of a moving picture. It simply is there from beat `at` of this page on.
        z: 0 photos and papers, 1 cut-outs and moving pictures, 2 words. A higher z always stays in front."""
        self.things.append(dict(make=make, x=x, y=y, deg=deg, t=self.at(at), flip=flip, size=size, mode=mode, live=live, z=z, k=len(self.things), end=self.at(until) if until is not None else 1e9)); return self

    def quad(self, x, y, w, h, deg):
        r = np.deg2rad(deg); c, s = np.cos(r), np.sin(r); q = np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2
        return np.stack([x + q[:, 0] * c - q[:, 1] * s, y + q[:, 0] * s + q[:, 1] * c], 1)

    def mask(self, x, y, w, h, deg):
        m = np.zeros(self.guard.shape, np.uint8); cv2.fillConvexPoly(m, np.round(self.quad(x, y, w, h, deg) / self.G).astype(np.int32), 1); return m.astype(bool)

    def keep(self, x, y, w, h, deg=0, k=1.):
        """Nothing that comes later may cover this."""
        m = self.mask(x, y, w, h, deg); self.guard[m] = np.maximum(self.guard[m], k); return self

    # words
    def inside(self, x, y, w, h, deg, gap=42):
        """Move words just enough that the slow camera never pushes them out of the picture."""
        r = np.deg2rad(deg); a, b = (abs(w * np.cos(r)) + abs(h * np.sin(r))) / 2, (abs(w * np.sin(r)) + abs(h * np.cos(r))) / 2; x0, x1, y0, y1 = 0, W, 0, H
        for cx, cy, z in self.cam: u, v = W / 2 / z, H / 2 / z; cx, cy = min(max(cx, u), W - u), min(max(cy, v), H - v); x0, x1, y0, y1 = max(x0, cx - u), min(x1, cx + u), max(y0, cy - v), min(y1, cy + v)
        if 2 * a > x1 - x0 - 2 * gap: print('page', self.n, 'words too wide', round(2 * a))
        return min(max(x, x0 + gap + a), x1 - gap - a), min(max(y, y0 + 22 + b), y1 - 22 - b)

    def say(self, text, x, y, at, style='fell', size=58, deg=None, until=None, **kw):
        st = dict(fell=dict(font='IMFeENrm28P', paper='blush', ink='navy'), ital=dict(font='IMFeENit28P', paper='ice', ink='navy'), type=dict(font='SpecialElite', paper='white', ink='night', leading=1.16), note=dict(font='ReenieBeanie', paper='white', ink='blue', rules=True, leading=.98), brush=dict(font='CaveatBrush', paper='manila', ink='black', leading=.98),
                  marker=dict(font='PermanentMarker', paper='kraft', ink='black'), label=dict(font='Anton', paper='red', ink='white', sides='lr', rough=.3, pad=(18, 9)), dark=dict(font='IMFeENrm28P', paper='night', ink='rose'), post=dict(font='ReenieBeanie', paper='yellow', ink='black', sides='', pad=(26, 26), leading=.95, align='center'),
                  apple=dict(font='HomemadeApple', paper='cream', ink='blue', leading=1.5), display=dict(font='AbrilFatface', paper='rose', ink='navy'))[style]
        o = {**st, **kw}; o.setdefault('seed', self.seed + len(self.things)); deg = float(self.rng.uniform(-2.2, 2.2)) if deg is None else deg; sp = P.clipping(text, size=size, **o); x, y = self.inside(x, y, sp.w, sp.h, deg); self.keep(x, y, sp.w + 10, sp.h + 8, deg, 3.)
        return self.put(sp, x, y, deg, at, z=2, until=until)

    def loud(self, word, x, y, at, size=150, deg=0, step=0., until=None, free=False, **kw):
        """Cut-out letters. step: beats between letters (0: all at once)."""
        L, w = P.ransom(word, size, kw.pop('seed', self.seed + len(word)), **kw); r = np.deg2rad(deg); x, y = (x, y) if free else self.inside(x, y, w + 20, size * 1.1, deg); self.keep(x, y, w + 16, size * 1.15, deg, 3.)
        for i, (s, a, b, t) in enumerate(L): self.put(s, x + a * np.cos(r) - b * np.sin(r), y + a * np.sin(r) + b * np.cos(r), t + deg, (at or 0) + i * step if at is not None else None, z=2, until=until)
        return self

    # pictures placed by hand
    def hero(self, i, kind, x, y, h, deg=0, at=0, ratio=None, zoom=1., focus=None, flip=False, guard=1.5, z=0, until=None, **kw):
        sp, faces = self.piece(i, kind, h, ratio, zoom, focus, **kw); self.note(sp, faces, x, y, deg, flip, guard)
        if z: self.keep(x, y, sp.w * .9, sp.h * .9, deg, guard)
        return self.put(sp, x, y, deg, at, flip, z=z, until=until)

    def cut(self, i, x, y, h, deg=0, at=0, flip=False, guard=1.2, until=None, z=1, **kw):
        sp = cut_out(i, h, self.seed + i, **kw); self.cover += self.mask(x, y, sp.w * .8, sp.h * .94, deg); self.keep(x, y, sp.w * .62, sp.h * .9, deg, guard); return self.put(sp, x, y, deg, at, flip, z=z, until=until)

    def piece(self, i, kind, h, ratio=None, zoom=1., focus=None, **kw):
        r = PICS[i]; ratio = ratio or float(np.clip(r['w'] / r['h'], .62, 1.5)); w = h * ratio; seed = self.seed * 7 + i; look = kw.pop('look', 'girl'); f = []; src = None
        if look.startswith('people:'): src, look = people(i, *look[7:].split(',')), 'as it is'
        if kind == 'torn':
            a, f = cropped(i, w, h, zoom, focus, src); sp = P.torn(P.worn(P.grade(a, look), seed, 0, .5), seed, kw.get('sides', 'trbl'), kw.get('rough', 1.), kw.get('core', 1.)); b = (0, 0)
        elif kind in ('print', 'deckle'):
            a, f = cropped(i, w, h, zoom, focus, src); q = kw.get('border', 11); sp = P.print_(P.grade(a, look), seed, q, kw.get('color', 'white'), kind == 'deckle'); b = (q, q)
        elif kind == 'polaroid':
            w = h * .98; a, f = cropped(i, w, h, zoom, focus, src); d = DATE(i); words = kw.get('words', f'{MONTH[int(d[1])]} {d[0]}' if len(d) > 1 and d[0].isdigit() else ''); sp = P.polaroid(P.grade(a, look), seed, words); b = (15, 15)
        elif kind == 'dots':
            a, f = cropped(i, w, h, zoom, focus, src); ink, pap = kw.get('inks', ('black', 'cream')); sp = P.torn(P.dots(a, ink, pap, kw.get('pitch', max(4.2, h / 92)), seed), seed, kw.get('sides', 'trbl'), .8); b = (0, 0)
        elif kind == 'stamp':
            a, f = cropped(i, w, h, zoom, focus, src); d = DATE(i); sp = P.stamp(a, seed, kw.get('ink', 'red'), d[0] if len(d) > 1 and d[0].isdigit() else '', kw.get('full', True)); b = (13, 13)
        else: raise ValueError(kind)
        return sp, [((b[0] + x * w) / sp.w - .5, (b[1] + y * h) / sp.h - .5, u * w / sp.w, v * h / sp.h) for x, y, u, v in f]

    def spots(self, sp, faces, x, y, deg, flip):
        r = np.deg2rad(deg); c, s = np.cos(r), np.sin(r)
        for fx, fy, fw, fh in faces:
            a, b = (fx + fw / 2) * sp.w * (-1 if flip else 1), (fy + fh / 2) * sp.h; yield x + a * c - b * s, y + a * s + b * c, fw * sp.w, fh * sp.h

    def note(self, sp, faces, x, y, deg, flip, k):
        self.cover += self.mask(x, y, sp.w, sp.h, deg); self.faces *= .93
        for a, b, w, h in self.spots(sp, faces, x, y, deg, flip): m = self.mask(a, b, w * 1.1, h * 1.25, deg); self.faces[m] = np.maximum(self.faces[m], k)
        if not faces: m = self.mask(x, y, sp.w * .5, sp.h * .5, deg); self.faces[m] = np.maximum(self.faces[m], k * .6)

    def fill(self, ids, first=1, last=None, sizes=(300, 420), mix=None, looks=('warm',), inks=(('black', 'cream'),), turn=6, area=None, big=(), step=None, stampinks=('red', 'teal', 'blue', 'green', 'brown', 'purple'), together=1, upside=False, edge=.16, hide=1.3, ready=.3):
        """Lays many photos, one cut at a time, each where it looks best and covers no face and no words."""
        mix = mix or dict(torn=5, deckle=2, print=2, polaroid=2, stamp=2, dots=2); names, wt = list(mix), np.array(list(mix.values()), float); wt /= wt.sum(); rng = self.rng; n = len(ids)
        last = (self.b1 - (self.b0 or 0) - 2) if last is None else last; groups = int(np.ceil(n / together)); there = int(round(groups * ready)); when = [0.] * there + list(np.linspace(first, last, groups - there)); when = [round(v * 2) / 2 for v in when];   # some are there from the start
        area = area or (40, 40, W - 40, H - 40); prev = None
        for j, i in enumerate(ids):
            kind = names[rng.choice(len(names), p=wt)]
            if kind == prev and kind in ('polaroid', 'dots', 'stamp') and len(names) > 1: kind = names[int(np.argmax(wt))]
            prev = kind; h = rng.uniform(*sizes) * (1.45 if i in big else 1.); r = PICS[i]; land = r['w'] > r['h']; h *= .8 if land else 1.
            if kind == 'stamp': h = min(h, 250) * .82
            if kind == 'polaroid': h = min(h * .8, 330)
            kw = dict(look=str(rng.choice(looks)))
            if kind == 'dots': kw['inks'] = inks[rng.integers(len(inks))]
            if kind == 'stamp': kw.update(ink=str(rng.choice(stampinks)), full=rng.random() < .55)
            sp, faces = self.piece(i, kind, h, zoom=1.0 if r['faces'] and max(f[3] for f in r['faces']) > .2 else 1.25 if r['faces'] else 1., **kw); best = None
            for _ in range(260):
                x, y, d = rng.uniform(area[0], area[2]), rng.uniform(area[1], area[3]), float(np.clip(rng.normal() * turn * .6, -turn * 1.6, turn * 1.6)); m = self.mask(x, y, sp.w, sp.h, d); cells = max(1, int(sp.w * sp.h / self.G ** 2)); seen = m.sum() / cells
                c = hide * (np.minimum(self.guard[m], 1.5).sum() / cells) + 6. * (np.maximum(0, self.faces[m] - .25).sum() / cells) + 1.1 * (np.minimum(self.cover[m], 3).sum() / cells) + (4. * max(0, 1 - edge - seen))
                for a, b, fw, fh in self.spots(sp, faces, x, y, d, False):
                    fm = self.mask(a, b, fw, fh * 1.1, d); c += 5. * np.minimum(self.guard[fm], 1.).sum() / max(1, fm.sum())
                    c += 6. * (max(0, 30 - (a - fw / 2)) + max(0, a + fw / 2 - W + 30) + max(0, 30 - (b - fh / 2)) + max(0, b + fh / 2 - H + 30)) / 100
                if best is None or c < best[0]: best = (c, x, y, d)
            _, x, y, d = best; self.note(sp, faces, x, y, d, False, 1.1); self.put(sp, x, y, d + (180 if upside else 0), when[j // together])
            if kind in ('torn', 'print', 'deckle') and rng.random() < .3: self.bit(x, y, sp, d, when[j // together])
        return self

    def bit(self, x, y, sp, d, at):
        """Something holding a photo down: tape, a pin or a staple."""
        rng = self.rng; r = np.deg2rad(d); k = rng.random(); s = int(rng.integers(1e6))
        def rel(a, b): return x + a * np.cos(r) - b * np.sin(r), y + a * np.sin(r) + b * np.cos(r)
        if k < .6:
            c, pat = [((226, 204, 150), None), ((226, 204, 150), None), ('teal', 'stripe'), ('pink', 'dots'), ('red', 'dots'), ('yellow', 'check'), ('sky', 'stripe')][rng.integers(7)]; self.put(P.tape(float(rng.uniform(70, 120)), s, c, 26, .78, pat), *rel(rng.uniform(-.2, .2) * sp.w, -sp.h / 2 + 4), d + float(rng.uniform(-9, 9)), at)
        elif k < .82: self.put(P.pin(str(rng.choice(['red', 'yellow', 'teal', 'blue'])), 20), *rel(rng.uniform(-.1, .1) * sp.w, -sp.h / 2 + 16), 0, at)
        else: self.put(P.staple(30), *rel(-sp.w / 2 + 34, -sp.h / 2 + 18), d + float(rng.uniform(-30, 30)), at)

    def group(self, ids, kind, x, y, h, deg=0, at=0, cols=3, looks=None, guard=1., ratio=None, **kw):
        """Several photos in one piece: block (joined stamps), booth or film."""
        ratio = ratio or dict(block=.82, booth=1.2, film=1.35)[kind]; n = len(ids); looks = looks or ['warm']; ph = h / (((n + cols - 1) // cols) if kind == 'block' else n if kind == 'booth' else 1) - (18 if kind == 'block' else 10 if kind == 'booth' else 50)
        pics = [cropped(i, ph * ratio, ph, 1.15 if PICS[i]['faces'] and max(f[3] for f in PICS[i]['faces']) < .3 else 1.)[0] for i in ids]
        if kind != 'block' or kw.get('full', True): pics = [P.grade(p, looks[k % len(looks)]) for k, p in enumerate(pics)]
        sp = P.block(pics, cols, self.seed, **kw) if kind == 'block' else P.strip(pics, self.seed + ids[0], kind, ids[0] % 30); self.cover += self.mask(x, y, sp.w, sp.h, deg); self.keep(x, y, sp.w * .86, sp.h * .86, deg, guard); return self.put(sp, x, y, deg, at)

    def moving(self, src, x, y, h, deg=0, at=0, secs=3., start=0., kind='print', box=None, look='girl', guard=2., speed=1., fps=12, until=None, swing=False):
        """A piece of video playing inside a still print. src: a photo number with its own live clip, or a file name."""
        frames = clip_frames(src, start, secs, fps, h, box, speed); frames = frames + frames[-2:0:-1] if swing else frames; seed = self.seed + len(self.things)
        def make(k):
            a = P.grade(frames[k], look); return P.print_(a, seed, 11) if kind == 'print' else P.torn(a, seed) if kind == 'torn' else P.polaroid(a, seed)
        first = make(0); self.cover += self.mask(x, y, first.w, first.h, deg); self.keep(x, y, first.w * .94, first.h * .94, deg, guard); return self.put(make, x, y, deg, at, live=(len(frames), fps, swing), z=1, until=until)

    def punch(self, b0, b1, x, y, zoom, zoom2=None, x2=None, y2=None):
        """The camera cuts in close between two beats of this page."""
        self.cuts.append((self.at(b0), self.at(b1), (x, y, zoom), (x if x2 is None else x2, y if y2 is None else y2, zoom2 or zoom * 1.03))); return self

    # drawing
    def base(self, under=None):
        pg = P.sheet_of(self.ground, px(H), px(W), self.seed)
        return pg

    def order(self):
        return sorted(self.things, key=lambda o: (o['t'], o['z'], o['k']))

    def frames(self, under=None, only=None):
        """Gives (time, page picture) for every film frame; the picture is reused while nothing changes."""
        todo = self.order(); base = self.base(under); done = 0; n0, n1 = int(round(self.t0 * FPS)), int(round(self.t1 * FPS)); front, key, shown = [], None, None
        for n in range(n0, n1):
            t = (n + .5) / FPS   # the same rounding as n0, so a new page is complete in its first frame
            while done < len(todo) and todo[done]['t'] <= t:
                o = todo[done]; done += 1
                if o['z'] or o['live']: front.append(o)
                else: P.lay(base, o['make'], o['x'], o['y'], o['deg'], o['flip'], o['size'], o['mode'])
            if only is not None and n not in only: continue
            front = [o for o in front if o['end'] > t]; step = lambda o: (int((t - o['t']) * o['live'][1]) % o['live'][0] if o['live'][2] else min(o['live'][0] - 1, int((t - o['t']) * o['live'][1]))) if o['live'] else 0
            k = (done, len(front), tuple(step(o) for o in front if o['live']))
            if k != key:
                key = k; shown = base.copy()
                for o in sorted(front, key=lambda o: (o['z'], o['t'], o['k'])):
                    i = step(o); sp = o['make'](i) if o['live'] else o['make']; P.lay(shown, sp, o['x'], o['y'], o['deg'], o['flip'], o['size'], o['mode'], keep=not o['live'])
                shown = glow(shown)
            yield n, t, shown

    def final(self, under=None):
        last = int(round(self.t1 * FPS)) - 1
        for _, _, p in self.frames(under, {last}): return p.copy()

    def view(self, t):
        for a, b, u, v in self.cuts:
            if a <= t < b: k = (t - a) / max(.01, b - a); return tuple(p + (q - p) * k for p, q in zip(u, v))
        k = (t - self.t0) / max(.01, self.t1 - self.t0); return tuple(p + (q - p) * k for p, q in zip(*self.cam))


def glow(a):
    """Old film: the lights bleed a little pink, the darks are never quite black and lean to blue."""
    h, w = a.shape[:2]; s = cv2.resize(a, (w // 8, h // 8), interpolation=cv2.INTER_AREA).astype(np.float32); s = np.clip(s - 150, 0, 255) * np.array([.42, .17, .28], np.float32); s = cv2.GaussianBlur(s, (0, 0), 9)
    return cv2.add(cv2.LUT(a, FADE), np.clip(cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR), 0, 255).astype(np.uint8))


_x = np.arange(256) / 255.
FADE = (np.clip(np.stack([.035 + .95 * _x, .025 + .935 * _x, .085 + .895 * _x], 1), 0, 1) * 255).astype(np.uint8)[:, None, :]


@lru_cache(8)
def people(i, *colors):
    """A black and white photo in which the people are printed in flat colours, from left to right; the last colour is for everything else."""
    a = photo(i); h, w = a.shape[:2]; m = cv2.imread(str(LOVE / 'cut' / f'{i:03d}-human.png'), 0).astype(np.float32) / 255; m = cv2.resize(m, (w, h)) if m.shape != (h, w) else m; f = sorted(PICS[i]['faces'], key=lambda b: -b[2] * b[3])[:len(colors) - 1]; f = sorted(f, key=lambda b: b[0]); X, Y = np.meshgrid(np.arange(w) / h, np.arange(h) / h); d = []
    for x, y, u, v in [b[:4] for b in f]: cx, cy, r = (x + u / 2) * w / h, y + v / 2, u * w / h; d.append(np.hypot(X - cx, np.where(Y > cy, (Y - cy) * .35, Y - cy)) / r)
    who = np.argmin(np.stack(d), 0); out = P.grade(a, 'two:night,' + colors[-1]).astype(np.float32)
    for k in range(len(f)): z = cv2.GaussianBlur(m * (who == k), (0, 0), 1.6)[..., None]; out = out * (1 - z) + P.grade(a, 'flat:' + colors[k]).astype(np.float32) * z
    return np.clip(out, 0, 255).astype(np.uint8)


_clips = {}
def clip_frames(src, start, secs, fps, h, box, speed):
    key = (src, start, secs, fps, h, box, speed)
    if key in _clips: return _clips[key]
    path = PICS[src]['clip'] if isinstance(src, int) else str(Path(CFG['originals']) / src); hh = px(h); vf = f'setpts=PTS/{speed},fps={fps}' + (f',crop=iw*{box[2] - box[0]}:ih*{box[3] - box[1]}:iw*{box[0]}:ih*{box[1]}' if box else '') + f',scale=-2:{hh // 2 * 2}'
    info = subprocess.run(['ffmpeg', '-v', 'error', '-ss', str(start), '-i', path, '-t', str(secs), '-vf', vf, '-f', 'image2pipe', '-c:v', 'bmp', '-'], capture_output=True).stdout; out, i = [], 0
    while i < len(info): n = int.from_bytes(info[i + 2:i + 6], 'little'); out.append(cv2.cvtColor(cv2.imdecode(np.frombuffer(info[i:i + n], np.uint8), 1), cv2.COLOR_BGR2RGB)); i += n
    assert out, f'no frames from {path}'; _clips[key] = out; return out


# ---- light, camera, film -----------------------------------------------------------------

def lights():
    rng = rng_of('light'); leaf = P.noise(rng, 300, 620, 90, 3); leaf = cv2.GaussianBlur((leaf > .06).astype(np.float32), (0, 0), 9); leaf = cv2.resize(leaf, (620, 300))
    y = np.linspace(0, 1, 420)[:, None] * np.ones((1, 620)); bl = (np.sin(y * 2 * np.pi * 9) > -.15).astype(np.float32); bl = cv2.GaussianBlur(bl.astype(np.float32), (0, 0), 5); grain = [cv2.merge([np.round(cv2.GaussianBlur(rng.standard_normal((H + 64, W + 64)).astype(np.float32), (0, 0), .7) * 7.2).astype(np.int16)] * 3) for _ in range(3)]
    X, Y = np.meshgrid(np.linspace(-1, 1, W // 4), np.linspace(-1, 1, H // 4)); vig = np.clip(1.045 - .2 * np.clip(np.hypot((X + .12) * .82, Y + .1) - .38, 0, 9) ** 1.5 * 1.9, .4, 1.1).astype(np.float32); return leaf, bl, grain, vig


def shoot(pg, view, t, L, blinds=0., dim=1.):
    """One film frame: the camera looks at the page under slowly moving light."""
    leaf, bl, grain, vig = L; x, y, z = view; k = z / S; x, y = np.clip(x, W / 2 / z, W - W / 2 / z), np.clip(y, H / 2 / z, H - H / 2 / z); M = np.float32([[k, 0, W / 2 - x * z], [0, k, H / 2 - y * z]])
    f = cv2.warpAffine(pg, M, (W, H), flags=cv2.INTER_AREA if False else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); h, w = vig.shape
    sh = cv2.warpAffine(leaf, np.float32([[.95, .12, -60 + 14 * np.sin(t * .31)], [-.1, .95, 20 + 9 * np.sin(t * .23 + 1)]]), (w, h), borderMode=cv2.BORDER_REFLECT); li = vig * (1 - .09 * (1 - blinds) * sh)
    if blinds: b = cv2.warpAffine(bl, np.float32([[1, .0, 0], [.22, 1, -70 + 8 * np.sin(t * .2)]]), (w, h), borderMode=cv2.BORDER_REFLECT); li = li * (1 - .5 * blinds * (1 - b))
    li = li.astype(np.float32); li = cv2.resize(cv2.merge([li, li * .985 + .004, li * .995 + .006]) * dim, (W, H), interpolation=cv2.INTER_LINEAR); n = int(t * 12); r = rng_of('g', n); g = grain[n % 3][(a := int(r.integers(64))):a + H, (b := int(r.integers(64))):b + W]
    return cv2.add(cv2.multiply(f, li, dtype=cv2.CV_8U), g, dtype=cv2.CV_8U)


def one(job):
    """Renders one page to its own file."""
    import story
    n, out = job; cv2.setNumThreads(2); pages = story.pages(only={n}); pg = pages[n]; L = lights(); under = None
    ff = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', CFG.get('preset', 'medium'), '-crf', CFG.get('crf', '19'), '-pix_fmt', 'yuv420p', '-g', '60', out], stdin=subprocess.PIPE)
    for _, t, p in pg.frames(under): ff.stdin.write(shoot(p, pg.view(t), t, L, pg.blinds, float(np.clip((END - t) / 1.6, 0, 1)) ** .8).tobytes())
    ff.stdin.close(); ff.wait(); return n


def finish(n):
    import story
    cv2.setNumThreads(2); pg = story.pages(only={n})[n]; f = pg.final(); (WORK / 'final').mkdir(exist_ok=True); cv2.imwrite(str(WORK / 'final' / f'{n:02d}.png'), cv2.cvtColor(f, cv2.COLOR_RGB2BGR)); return n


def main():
    import story
    if len(sys.argv) < 2 or sys.argv[1] not in ('still', 'board', 'part', 'render'): raise SystemExit(__doc__)
    what = sys.argv[1]; names = story.NAMES; some = [int(a) for a in os.environ.get('PAGES', '').split(',') if a] or list(names)
    if what == 'still':
        n = int(sys.argv[2]); pg = story.pages(only={n})[n]; L = lights(); u = None
        want = {int(round(pg.t1 * FPS)) - 1 if a == 'end' else int(round((pg.t0 + float(a)) * FPS)): a for a in sys.argv[3:]}; n0, n1 = int(round(pg.t0 * FPS)), int(round(pg.t1 * FPS))
        if any(not n0 <= k < n1 for k in want): raise SystemExit(f'page {n} is {pg.t1 - pg.t0:.1f} seconds long')
        for k, t, p in pg.frames(u, want): cv2.imwrite(str(WORK / f'still-{n:02d}-{want[k]}.png'), cv2.cvtColor(shoot(p, pg.view(t), t, L, pg.blinds), cv2.COLOR_RGB2BGR))
    elif what == 'board':
        with ProcessPoolExecutor(4) as ex: list(ex.map(finish, some))
        L = lights(); cells = []
        for n in some: p = cv2.cvtColor(cv2.imread(str(WORK / 'final' / f'{n:02d}.png')), cv2.COLOR_BGR2RGB); pg = story.pages(only={n})[n] if os.environ.get('LIGHT') else None; c = cv2.resize(p, (960, 540), interpolation=cv2.INTER_AREA); cv2.putText(c, str(n), (8, 30), 0, 1, (0, 0, 0), 5); cv2.putText(c, str(n), (8, 30), 0, 1, (255, 230, 60), 2); cells.append(c)
        cols = int(os.environ.get('COLS', 2))
        while len(cells) % cols: cells.append(np.zeros_like(cells[0]))
        cv2.imwrite(str(WORK / os.environ.get('OUT', 'board.jpg')), cv2.cvtColor(np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    elif what == "part":
        n = int(sys.argv[2]); one((n, sys.argv[3]))
    elif what == 'render':
        d = WORK / 'parts'; d.mkdir(exist_ok=True); files = {n: str(d / f'{n:02d}.mp4') for n in names}
        with ProcessPoolExecutor(int(os.environ.get('WORKERS', 4))) as ex:
            for n in ex.map(one, [(n, files[n]) for n in some]): print('page', n, 'done', flush=True)
        (d / 'list.txt').write_text('\n'.join(f"file '{files[n]}'" for n in names)); subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', str(d / 'list.txt'), '-i', CFG['song'], '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', '-shortest', sys.argv[2]], check=True)


if __name__ == '__main__':
    main()
