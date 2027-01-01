"""Paper things: torn photos, cut-outs, stamps, prints, tape and clippings.

Every maker returns a Sprite: an image with its own soft shadow, ready to lay on a page.
Sizes are in film pixels (the film is 1920 x 1080). S is how much finer pages are drawn.
"""
import os
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

S = float(os.environ.get("DRAFT", 1.5))   # DRAFT=.75 draws quick previews
HERE = Path(__file__).resolve().parent
PAPER = {'cream': (240, 228, 202), 'white': (246, 242, 232), 'old': (226, 205, 165), 'kraft': (190, 150, 104), 'manila': (232, 204, 146),
         'pink': (238, 168, 170), 'yellow': (246, 208, 84), 'red': (196, 48, 38), 'teal': (62, 128, 124), 'blue': (70, 104, 150), 'black': (30, 27, 26),
         'orange': (228, 120, 50), 'green': (92, 120, 76), 'sky': (168, 200, 206), 'grey': (196, 190, 180),
         'rose': (244, 158, 184), 'hot': (232, 62, 112), 'coral': (244, 96, 108), 'blush': (250, 222, 222), 'powder': (160, 202, 236), 'ice': (222, 235, 245), 'cyan': (44, 178, 238), 'cobalt': (38, 66, 204), 'navy': (20, 26, 66), 'night': (15, 12, 24), 'magenta': (216, 30, 150)}
INK = {'black': (28, 24, 24), 'red': (186, 34, 30), 'blue': (34, 56, 120), 'teal': (16, 88, 92), 'brown': (84, 50, 28), 'white': (246, 240, 226), 'pink': (196, 52, 96), 'green': (38, 84, 52), 'purple': (88, 48, 110), 'orange': (206, 88, 24),
       'navy': (22, 26, 78), 'cobalt': (34, 56, 188), 'hot': (220, 44, 100), 'blush': (250, 222, 222), 'rose': (246, 160, 186), 'powder': (168, 208, 240), 'night': (18, 14, 28)}


def px(v):
    return int(round(v * S))


def rng_of(*key):
    return np.random.default_rng(abs(hash_(*key)) % 2 ** 32)


def hash_(*key):
    h = 2166136261
    for c in repr(key).encode():
        h = ((h ^ c) * 16777619) & 0xFFFFFFFF
    return h


def noise(rng, h, w, cell, octaves=4, gain=.5):
    """Soft cloudy noise, about -1..1."""
    out, amp, total = np.zeros((h, w), np.float32), 1., 0.
    for _ in range(octaves):
        small = rng.standard_normal((max(2, int(h / cell) + 3), max(2, int(w / cell) + 3))).astype(np.float32)
        out += amp * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        total += amp; cell = max(1., cell / 2); amp *= gain
    return out / (total * 1.1)


def wave(rng, n, parts):
    """A 1-D wandering line: sum of (size, smoothness) parts."""
    out = np.zeros(n, np.float32)
    for size, cell in parts:
        k = max(2, int(n / cell) + 3)
        out += size * cv2.resize(rng.standard_normal((1, k)).astype(np.float32), (n, 1), interpolation=cv2.INTER_CUBIC if cell > 2 else cv2.INTER_LINEAR)[0]
    return out


class Sprite:
    """rgb (uint8), alpha (0..1) and the darkness of its shadow, all the same size. cx, cy is the middle of the thing."""
    def __init__(self, rgb, a, shadow=(.42, 11, 9, 13), lift=1., seed=0):
        pad = px(34 * lift)
        h, w = a.shape
        self.w, self.h = w / S, h / S
        self.rgb = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        self.a = cv2.copyMakeBorder(a.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        self.shadow, self.lift, self.seed = shadow, lift, seed

    def turned(self, deg, flip=False, size=1.):
        """Rotated copy with the shadow falling the same way for every piece (light from the upper left)."""
        rgb, a = (self.rgb[:, ::-1], self.a[:, ::-1]) if flip else (self.rgb, self.a)
        h, w = a.shape
        r = np.deg2rad(deg); c, s = abs(np.cos(r)) * size, abs(np.sin(r)) * size
        W, H = int(h * s + w * c) + 2, int(h * c + w * s) + 2
        M = cv2.getRotationMatrix2D((w / 2, h / 2), -deg, size); M[0, 2] += W / 2 - w / 2; M[1, 2] += H / 2 - h / 2
        how = cv2.INTER_AREA if size < .7 else cv2.INTER_CUBIC
        rgb = cv2.warpAffine(rgb, M, (W, H), flags=how, borderMode=cv2.BORDER_REPLICATE); a = np.clip(cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR), 0, 1)
        dark, blur, dx, dy = self.shadow
        if not dark:
            return rgb, a, None
        l = self.lift * S
        small = cv2.resize(a, (max(2, W // 4), max(2, H // 4)), interpolation=cv2.INTER_AREA)
        soft = cv2.GaussianBlur(small, (0, 0), blur * l / 4 + .5)
        # Paper never lies quite flat: the shadow is deeper where a corner lifts.
        lift = 1 + .45 * noise(rng_of('lift', self.seed), soft.shape[0], soft.shape[1], max(soft.shape) / 2.2, 1)
        soft = cv2.warpAffine(soft * np.clip(lift, .35, 1.7), np.float32([[1, 0, dx * l / 4], [0, 1, dy * l / 4]]), (soft.shape[1], soft.shape[0]))
        soft = cv2.resize(soft, (W, H), interpolation=cv2.INTER_LINEAR)
        close = cv2.warpAffine(cv2.GaussianBlur(a, (0, 0), 2.2 * S), np.float32([[1, 0, 1.6 * S], [0, 1, 2.4 * S]]), (W, H))
        return rgb, a, 1 - (1 - np.clip(soft * dark, 0, .8)) * (1 - close * .34)


def lay(page, sp, x, y, deg=0, flip=False, size=1., mode='over', keep=False):
    """Lays a sprite on a page (uint8 rgb) with its middle at x, y."""
    key = (deg, flip, size); got = getattr(sp, 'kept', None)
    rgb, a, sh = got[1] if got and got[0] == key else sp.turned(deg, flip, size)
    if keep: sp.kept = (key, (rgb, a, sh))
    h, w = a.shape; x0, y0 = int(round(x * S - w / 2)), int(round(y * S - h / 2))
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(page.shape[1], x0 + w), min(page.shape[0], y0 + h)
    if X1 <= X0 or Y1 <= Y0:
        return page
    cut = (slice(Y0 - y0, Y1 - y0), slice(X0 - x0, X1 - x0)); to = page[Y0:Y1, X0:X1].astype(np.float32); al = a[cut][..., None]
    if sh is not None:
        to *= 1 - sh[cut][..., None] * np.array([.93, .97, 1.], np.float32)
    src = rgb[cut].astype(np.float32)
    if mode == 'multiply':
        src = to * src / 255
    page[Y0:Y1, X0:X1] = np.clip(to * (1 - al) + src * al, 0, 255).astype(np.uint8)
    return page


# ---- surfaces ----------------------------------------------------------------------------

def sheet_of(color, h, w, seed, grain=1., stain=1.):
    """A sheet of paper, h x w real pixels."""
    rng = rng_of('sheet', seed)
    base = np.array(PAPER.get(color, color), np.float32)
    dark = base.mean() < 90
    tone = noise(rng, h, w, max(h, w) / 3, 3) * 9 * stain + noise(rng, h, w, 7 * S, 3) * 4 * grain + rng.standard_normal((h, w)).astype(np.float32) * 2.6 * grain
    im = base[None, None] + tone[..., None] * (np.array([1.1, 1.2, 1.2], np.float32) if dark else np.array([.9, 1., 1.15], np.float32))
    if stain:
        d = np.minimum.reduce([np.add.outer(np.zeros(h), np.minimum(np.arange(w), w - 1 - np.arange(w))), np.add.outer(np.minimum(np.arange(h), h - 1 - np.arange(h)), np.zeros(w))]).astype(np.float32)
        edge = np.exp(-np.maximum(0, d + noise(rng, h, w, 60 * S, 2) * 20 * S) / (26 * S))
        im *= 1 - (edge * .16 * stain)[..., None] * np.array([.7, 1., 1.5], np.float32)
    return np.clip(im, 0, 255).astype(np.uint8)


def worn(im, seed, folds=0, amount=1.):
    """Fold lines and soft wear over any picture of paper."""
    h, w = im.shape[:2]; rng = rng_of('worn', seed); out = im.astype(np.float32)
    shade = noise(rng, max(2, h // 6), max(2, w // 6), max(h, w) / 14, 3); gx = cv2.Sobel(shade, cv2.CV_32F, 1, 1, ksize=3)
    out *= 1 + (cv2.resize(gx, (w, h)) * .5 * amount)[..., None]
    for _ in range(folds):
        up = rng.random() < .5; at = rng.uniform(.25, .75) * (w if up else h); n = h if up else w
        line = at + wave(rng, n, [(2 * S, 90 * S), (.5 * S, 6)]); d = (np.arange(w if up else h)[:, None] - line[None]).astype(np.float32)
        d = d.T if up else d
        out *= 1 + ((np.exp(-(d / (1.1 * S)) ** 2) * .22) - np.exp(-((d - 5 * S) / (5 * S)) ** 2) * .1)[..., None] * amount
    return np.clip(out, 0, 255).astype(np.uint8)


def tear(h, w, seed, sides='trbl', rough=1., core=1.):
    """Two masks: the paper, and the printed face that tore away a little further in."""
    rng = rng_of('tear', seed); big = 99999.
    X, Y = np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
    paper, face = np.full((h, w), big, np.float32), np.full((h, w), big, np.float32)
    for side in 'trbl':
        n = w if side in 'tb' else h
        if side in sides:
            line = np.abs(wave(rng, n, [(7 * rough * S, 130 * S), (4 * rough * S, 34 * S)])) + wave(rng, n, [(1.7 * rough * S, 9 * S), (.8 * S, 2.5)]) + 3 * S
            inner = line + np.maximum(.6 * S, (5.5 * S + wave(rng, n, [(5 * S, 70 * S), (2.6 * S, 15 * S), (1.1 * S, 3)])) * core)
        else:
            line = inner = np.zeros(n, np.float32)
        d = {'t': lambda l: Y[:, None] - l[None], 'b': lambda l: (h - 1 - Y)[:, None] - l[None], 'l': lambda l: X[None] - l[:, None], 'r': lambda l: (w - 1 - X)[None] - l[:, None]}[side]
        paper = np.minimum(paper, d(line)); face = np.minimum(face, d(inner))
    fuzz = rng.standard_normal((h, w)).astype(np.float32); fuzz = cv2.GaussianBlur(fuzz, (0, 0), .8) * 2
    return np.clip(paper + fuzz * .8 + .5, 0, 1), np.clip(face + fuzz * 1.3 + .5, 0, 1)


def torn(im, seed, sides='trbl', rough=1., core=1., color=(247, 241, 228), **kw):
    """Any picture torn out by hand, with the white of the paper showing along the tear."""
    h, w = im.shape[:2]; paper, face = tear(h, w, seed, sides, rough, core)
    rng = rng_of('core', seed); fib = np.array(color, np.float32)[None, None] * (1 + noise(rng, h, w, 3 * S, 2)[..., None] * .07)
    f = face[..., None]; edge = cv2.GaussianBlur(face, (0, 0), 1.5 * S)[..., None]
    out = im * f + fib * (1 - .16 * edge) * (1 - f)
    return Sprite(np.clip(out, 0, 255).astype(np.uint8), paper, seed=seed, **kw)


# ---- photos ------------------------------------------------------------------------------

def grade(im, look='warm'):
    """One family of colours for photos from many phones."""
    f = im.astype(np.float32) / 255; g = (f @ np.array([.3, .59, .11], np.float32))[..., None]
    if look == 'warm':
        f = g + (f - g) * .94; f = f + .06 * np.sin((f - .5) * np.pi) * .9; f = .035 + f * .945; f *= np.array([1.03, .992, .93], np.float32)
    elif look == 'fade':
        f = g + (f - g) * .62; f = .1 + f * .84; f *= np.array([1.05, .98, .84], np.float32)
    elif look == 'bw':
        f = np.repeat(np.clip((g - .5) * 1.28 + .5, 0, 1), 3, 2) * np.array([1., .975, .93], np.float32) * .96 + .02
    elif look == 'noir':
        f = np.repeat(np.clip((g - .46) * 1.75 + .42, 0, 1), 3, 2) * np.array([1., .98, .95], np.float32)
    elif look in ('girl', 'boy', 'open'):      # a colour photo on old film. girl: navy in the shadows, pink in the lights. boy: plum in the shadows, blue in the lights. open: like girl, but yellow and green stay
        lo, hi = np.percentile(g, (1, 99)); f = np.clip((f - lo) / max(.35, hi - lo), 0, 1); g = (f @ np.array([.3, .59, .11], np.float32))[..., None]; h = f - g; h[..., 1] *= .72; t = g * g * (3 - 2 * g)
        if look != 'open': yellow = np.clip(np.minimum(f[..., 0], f[..., 1]) - f[..., 2], 0, 1); green = np.clip(f[..., 1] - np.maximum(f[..., 0], f[..., 2]), 0, 1); h = h + np.stack([-yellow * .12 + green * .1, -yellow * .26 - green * .6, yellow * .62 + green * .25], 2)
        dark, light = ((.07, .07, .36), (1., .86, .92)) if look != 'boy' else ((.24, .05, .3), (.86, .94, 1.)); f = .52 * (g + h * 1.12) + .48 * (np.array(dark, np.float32) * (1 - t) + np.array(light, np.float32) * t) + h * .3; f = np.clip((f - .5) * 1.1 + .52, 0, 1)
    elif look[:4] in ('tone', 'flat', 'two:'):   # one flat colour on black; one flat colour with soft shading; two colours
        lo, hi = np.percentile(g, (3, 97)); k = np.clip((g - lo) / max(.08, hi - lo), 0, 1); k = k * k * (3 - 2 * k) * .55 + k * .45; names = look.split(':')[1].split(','); c = lambda n: np.array(PAPER.get(n, INK.get(n)), np.float32) / 255
        gr = cv2.GaussianBlur(rng_of('film', im.shape, look).standard_normal(g.shape[:2]).astype(np.float32), (0, 0), .8)[..., None]
        if look[:4] == 'tone': k = np.clip(k * 1.16 - .1 + gr * .17 * (.35 + k), 0, 1); f = np.array([.05, .04, .08], np.float32) * (1 - k) + c(names[0]) * 1.02 * k
        elif look[:4] == 'flat': k = np.clip(.2 + .92 * k + gr * .09, 0, 1.12); f = c(names[0]) * k
        else: k = np.clip(k + gr * .12, 0, 1); f = c(names[0]) * (1 - k) + c(names[1]) * k
    elif look.startswith('duo:'):
        a, b = look[4:].split(','); k = np.clip((g - .5) * 1.3 + .5, 0, 1); A, B = np.array(INK[a], np.float32) / 255, np.array(PAPER[b], np.float32) / 255; f = A + (B - A) * k
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)


def crop(im, w, h, focus=(.5, .5), zoom=1.):
    """Cuts im to the shape w x h (film pixels), keeping focus in view, at page resolution."""
    H, W = im.shape[:2]; k = max(w / W, h / H) * zoom; cw, ch = w / k, h / k
    x = min(max(0, focus[0] * W - cw / 2), W - cw); y = min(max(0, focus[1] * H - ch / 2), H - ch)
    M = np.float32([[k * S, 0, -x * k * S], [0, k * S, -y * k * S]])
    small = im
    while k * S < .5:
        small = cv2.pyrDown(small); M[:, :2] *= 2; k *= 2
    return cv2.warpAffine(small, M, (px(w), px(h)), flags=cv2.INTER_AREA if k * S < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def framed(im, border, color='white', bottom=None, seed=0):
    b, d = px(border), px(bottom if bottom is not None else border); h, w = im.shape[:2]
    out = sheet_of(color, h + b + d, w + 2 * b, seed, .5, .35); out[b:b + h, b:b + w] = im
    cv2.rectangle(out, (b - 1, b - 1), (b + w, b + h), tuple(int(c * .8) for c in PAPER[color]), 1); return out


def print_(im, seed, border=12, color='white', deckle=False):
    im = worn(framed(im, border, color, seed=seed), seed, 0, .5); h, w = im.shape[:2]; a = np.ones((h, w), np.float32)
    if deckle:
        t = np.arange(max(h, w)); k = 2.2 * S * np.abs(np.sin(t / (4.2 * S))) + wave(rng_of('deckle', seed), max(h, w), [(.8 * S, 20)])
        X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)); d = np.minimum.reduce([X - k[None, :h].T, w - 1 - X - k[None, :h].T, Y - k[None, :w], h - 1 - Y - k[None, :w]]); a = np.clip(d + .5, 0, 1)
    return Sprite(im, a, seed=seed)


def polaroid(im, seed, words='', font='ReenieBeanie'):
    im = framed(im, 15, 'white', 62, seed)
    if words:
        write(im, words, im.shape[1] / 2, im.shape[0] - px(31), font, 40, 'blue', turn=rng_of('p', seed).uniform(-3, 3))
    return Sprite(worn(im, seed, 0, .4), np.ones(im.shape[:2], np.float32), seed=seed)


def dots(im, ink='black', paper='cream', pitch=7., seed=0, angle=45):
    """Halftone print: one ink, on coloured paper."""
    h, w = im.shape[:2]; g = im.astype(np.float32) @ np.array([.3, .59, .11], np.float32) / 255
    lo, hi = np.percentile(g, (2, 98)); g = np.clip((g - lo) / max(.05, hi - lo), 0, 1) ** .85
    p = pitch * S; r = np.deg2rad(angle); X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    u, v = (X * np.cos(r) + Y * np.sin(r)) * 2 * np.pi / p, (-X * np.sin(r) + Y * np.cos(r)) * 2 * np.pi / p
    cell = .5 + .25 * (np.cos(u) + np.cos(v)); g = .5 * cv2.GaussianBlur(g, (0, 0), p * .22) + .5 * g
    k = np.clip((cell - (g * 1.02 - .01)) * p * .42 + .5, 0, 1)[..., None]
    base = sheet_of(paper, h, w, seed, .8, .5).astype(np.float32); rng = rng_of('dots', seed); k = k * (1 - .14 * np.clip(noise(rng, h, w, 26 * S, 3) + .2, 0, 1))[..., None]
    I = np.array(INK[ink], np.float32)
    return np.clip(base * (1 - k) + (I if ink == 'white' else base * I / 255 * .35 + I * .65) * k, 0, 255).astype(np.uint8)


def perforated(h, w, seed=0, hole=4.3, gap=12.):
    """Mask of a postage stamp, h x w real pixels."""
    k = 2; m = np.ones((h * k, w * k), np.uint8) * 255; R = int(hole * S * k)
    for n, horiz in ((w * k, True), (h * k, False)):
        c = max(4, int(round(n / (gap * S * k))))
        for i in range(c + 1):
            t = int(i * n / c)
            for e in (0, (h if horiz else w) * k - 1):
                cv2.circle(m, (t, e) if horiz else (e, t), R, 0, -1, cv2.LINE_AA)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def stamp(im, seed, ink='red', value='', full=False, font='AbrilFatface-Regular'):
    """A photo as a postage stamp. im is the picture at page size."""
    b = px(13); h, w = im.shape[:2]; paper = sheet_of('white', h + 2 * b, w + 2 * b, seed, .6, .3)
    if full:
        pic = grade(im)
    else:
        g = im.astype(np.float32) @ np.array([.3, .59, .11], np.float32) / 255; lo, hi = np.percentile(g, (2, 97)); g = np.clip((g - lo) / max(.05, hi - lo), 0, 1)
        Y = np.arange(h, dtype=np.float32)[:, None]; line = .5 + .5 * np.sin(2 * np.pi * Y / (2.6 * S)); I, P = np.array(INK[ink], np.float32), np.array((247, 240, 224), np.float32)
        k = np.clip(1 - g, 0, 1); k = np.clip(k * .82 + (line - .5) * .26 * (k > .12), 0, 1)[..., None]; pic = P + (I - P) * k
    paper[b:b + h, b:b + w] = np.clip(pic, 0, 255).astype(np.uint8)
    c = INK[ink]; cv2.rectangle(paper, (b - 1, b - 1), (b + w, b + h), c, max(1, px(1.6)))
    if value:
        s = min(h, w) / S * .2; write(paper, value, b + w - px(6), b + h - px(s * .62), font, s, 'white', anchor='rm', edge=ink)
    return Sprite(paper, perforated(*paper.shape[:2], seed), shadow=(.4, 6, 5, 7), lift=.7, seed=seed)


def block(pics, cols, seed, inks=('red', 'teal', 'blue', 'green', 'brown', 'purple'), full=True, torn_side=''):
    """A sheet of photo stamps still joined together. pics are equal sized."""
    b = px(9); h, w = pics[0].shape[:2]; rows = (len(pics) + cols - 1) // cols; ch, cw = h + 2 * b, w + 2 * b
    out = sheet_of('white', rows * ch, cols * cw, seed, .6, .3); hole = np.ones(out.shape[:2], np.float32)
    for i, p in enumerate(pics):
        y, x = i // cols * ch, i % cols * cw; ink = inks[i % len(inks)]
        out[y + b:y + b + h, x + b:x + b + w] = grade(p) if full else grade(p, f'duo:{ink},white'); cv2.rectangle(out, (x + b - 1, y + b - 1), (x + b + w, y + b + h), INK[ink], max(1, px(1.5)))
    one = perforated(ch, cw)
    for i in range(rows * cols):
        y, x = i // cols * ch, i % cols * cw
        hole[y:y + ch, x:x + cw] = one if i < len(pics) else 0
    return Sprite(out, hole, seed=seed)


def strip(pics, seed, kind='booth', number=0):
    """Photo booth strip (upright) or a strip of film (lying down)."""
    h, w = pics[0].shape[:2]
    if kind == 'booth':
        b = px(9); out = sheet_of('white', len(pics) * (h + b) + b + px(8), w + 2 * b, seed, .4, .3)
        for i, p in enumerate(pics):
            out[b + i * (h + b):b + i * (h + b) + h, b:b + w] = p
        return Sprite(worn(out, seed, 0, .6), np.ones(out.shape[:2], np.float32), seed=seed)
    b, g = px(25), px(9); out = np.full((h + 2 * b, len(pics) * (w + g) + g, 3), (26, 20, 18), np.uint8); a = np.ones(out.shape[:2], np.float32)
    for i, p in enumerate(pics):
        out[b:b + h, g + i * (w + g):g + i * (w + g) + w] = p
    step, hw, hh = px(21), px(10), px(13)
    for x in range(px(5), out.shape[1] - hw, step):
        for y in (px(5), out.shape[0] - px(5) - hh):
            a[y:y + hh, x:x + hw] = 0
    for i in range(len(pics)):
        write(out, str(number + i), g + i * (w + g) + w * .5, b - px(4), 'CutiveMono-Regular', 11, 'orange')
    return Sprite(out, a, shadow=(.36, 7, 6, 9), seed=seed)


def scissors(im, mask, seed, border=9, color='white', eps=2.2, close=26):
    """A person cut out by hand. im and mask are at page size. look may be a grade, or a finished picture is used as it is."""
    m = (cv2.GaussianBlur(mask, (0, 0), 2) > .5).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        keep = [i for i in range(1, n) if st[i, 4] > st[1:, 4].max() * .12]; m = np.isin(lab, keep).astype(np.uint8)
    c = max(3, min(px(close), im.shape[0] // 26)) | 1; p = px(border) + c + 4; im = cv2.copyMakeBorder(im, p, p, p, p, cv2.BORDER_REPLICATE); m = cv2.copyMakeBorder(m, p, p, p, p, cv2.BORDER_CONSTANT, value=0)
    soft = cv2.copyMakeBorder(mask, p, p, p, p, cv2.BORDER_CONSTANT, value=0)
    fat = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px(border) + 1,) * 2)); fat = cv2.morphologyEx(fat, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (c, c)))
    cs, _ = cv2.findContours(fat, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); out = np.zeros([v * 2 for v in fat.shape], np.uint8)
    for c in cs:
        if cv2.contourArea(c) > 900: cv2.fillPoly(out, [cv2.approxPolyDP(c, eps * S, True) * 2], 255, cv2.LINE_AA)
    a = cv2.resize(out, fat.shape[::-1], interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    k = np.clip((cv2.GaussianBlur(soft, (0, 0), .9) - .35) / .4, 0, 1)[..., None]; paper = sheet_of(color, *a.shape, seed, .5, 0).astype(np.float32)
    ys, xs = np.where(a > .02); box = (slice(max(0, ys.min() - 1), ys.max() + 2), slice(max(0, xs.min() - 1), xs.max() + 2))
    return Sprite(np.clip(im * k + paper * (1 - k), 0, 255).astype(np.uint8)[box], a[box], shadow=(.46, 11, 10, 14), lift=1.1, seed=seed)


# ---- words -------------------------------------------------------------------------------

@lru_cache(None)
def font_of(name, size):
    hits = sorted((HERE / 'fonts').glob(name + '*.ttf')); return ImageFont.truetype(str(hits[0]), max(4, int(round(size * S))))


def ink_of(text, font, size, turn=0, space=0, leading=1.12, align='left', jitter=0., seed=0):
    """Draws words and gives back just their darkness, tightly cropped, plus the distance from the top to the first baseline."""
    f = font_of(font, size); lines = text.split('\n'); asc, desc = f.getmetrics(); step = size * S * leading; rng = rng_of('ink', text, seed)
    widths = [f.getlength(l) + space * S * max(0, len(l) - 1) for l in lines]; W = int(max(widths) + size * S * 1.6); H = int(step * (len(lines) - 1) + asc + desc + size * S)
    im = Image.new('L', (W, H), 0); d = ImageDraw.Draw(im); x0, y0 = size * S * .8, size * S * .4
    for i, l in enumerate(lines):
        x = x0 + {'left': 0, 'center': (max(widths) - widths[i]) / 2, 'right': max(widths) - widths[i]}[align]; y = y0 + i * step
        if not space and not jitter:
            d.text((x, y), l, font=f, fill=255)
        else:
            for k, c in enumerate(l):
                d.text((x + f.getlength(l[:k]) + k * space * S, y + rng.normal() * jitter * S), c, font=f, fill=int(255 - (rng.random() ** 3) * 90 * min(1, jitter * 2)))
    if turn:
        im = im.rotate(turn, Image.BICUBIC, expand=True)
    return np.asarray(im, np.float32) / 255


def write(im, text, x, y, font, size, ink='black', anchor='mm', turn=0, edge=None, **kw):
    """Writes straight onto a picture (real pixels for x, y)."""
    k = ink_of(text, font, size, turn, **kw); ys, xs = np.where(k > .05)
    if not len(ys): return
    k = k[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; h, w = k.shape
    x0 = int(x - {'l': 0, 'm': w / 2, 'r': w}[anchor[0]]); y0 = int(y - h / 2)
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(im.shape[1], x0 + w), min(im.shape[0], y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    k = k[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    if edge:
        e = cv2.dilate(k, np.ones((px(3),) * 2, np.uint8))[..., None]; im[Y0:Y1, X0:X1] = (im[Y0:Y1, X0:X1] * (1 - e) + np.array(INK[edge]) * e).astype(np.uint8)
    im[Y0:Y1, X0:X1] = np.clip(im[Y0:Y1, X0:X1] * (1 - k[..., None]) + np.array(INK[ink]) * k[..., None], 0, 255).astype(np.uint8)


def clipping(text, font='IMFeENrm28P', size=60, paper='old', ink='black', seed=0, pad=(22, 12), sides='trbl', rough=.55, mark=None, align='left', leading=1.06, jitter=0., space=0, scan=None, rules=False, lift=.8):
    """Words on a scrap of paper. mark: a word to run a highlighter over, as (word, colour)."""
    k = ink_of(text, font, size, leading=leading, align=align, jitter=jitter, space=space, seed=seed); ys, xs = np.where(k > .05); k = k[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    ph, pw = px(pad[1]) + px(size * .16), px(pad[0]) + px(size * .2); h, w = k.shape[0] + 2 * ph, k.shape[1] + 2 * pw
    if scan is not None:
        rng = rng_of('scan', seed, text); H, W = scan.shape[:2]; z = max(1, h / H, w / W); sc = cv2.resize(scan, None, fx=z, fy=z) if z > 1 else scan; y, x = rng.integers(0, sc.shape[0] - h + 1), rng.integers(0, sc.shape[1] - w + 1); im = sc[y:y + h, x:x + w].copy()
    else:
        im = sheet_of(paper, h, w, seed, 1., .7)
    f = im.astype(np.float32)
    if rules:
        step = size * S * leading; f0 = ph + (ink_base(font, size)) * S
        for i in range(-1, text.count('\n') + 3):
            y = int(f0 + i * step)
            if 0 < y < h - 2: f[y:y + 2] = f[y:y + 2] * .6 + np.array((120, 160, 190)) * .4
    if mark:
        for word, col in (mark if isinstance(mark, list) else [mark]):
            for li, line in enumerate(text.split('\n')):
                if word in line:
                    fo = font_of(font, size); a = fo.getlength(line[:line.index(word)]); b = a + fo.getlength(word); y = ph + li * size * S * leading; rng = rng_of('hl', word)
                    n = int(b - a + px(14)); top = y + size * S * .12 + wave(rng, n, [(1.5 * S, 40)]); bot = y + size * S * .98 + wave(rng, n, [(1.5 * S, 40)]); x0 = int(pw + a - px(7))
                    Y = np.arange(h)[:, None]; m = np.clip(Y - top[None], 0, 1) * np.clip(bot[None] - Y, 0, 1); e = min(w, x0 + n) - max(0, x0); c = np.array({'yellow': (255, 226, 60), 'pink': (255, 140, 170), 'orange': (255, 168, 70), 'green': (190, 226, 90), 'red': (236, 70, 56), 'rose': (255, 128, 172), 'powder': (132, 196, 255)}[col], np.float32) / 255
                    f[:, max(0, x0):max(0, x0) + e] *= 1 - m[:, :e, None] * (1 - c) * .92
    rng = rng_of('wear', seed, text); kk = np.zeros((h, w), np.float32); kk[ph:ph + k.shape[0], pw:pw + k.shape[1]] = k; kk *= .96 - .22 * np.clip(noise(rng, h, w, 14 * S, 3), 0, 1)
    f = f * (1 - kk[..., None]) + np.array(INK[ink], np.float32) * kk[..., None]
    return torn(worn(np.clip(f, 0, 255).astype(np.uint8), seed, 0, .6), ('clip', seed, text), sides, rough, .7, lift=lift, shadow=(.4, 8, 7, 9))


@lru_cache(None)
def ink_base(font, size):
    f = font_of(font, size); box = f.getbbox('x'); return box[3] / S - f.getbbox('Hg')[1] / S


LOUD = ['AbrilFatface-Regular', 'AlfaSlabOne-Regular', 'Anton-Regular', 'Bevan-Regular', 'BowlbyOne-Regular', 'Gloock-Regular', 'GravitasOne', 'Limelight-Regular', 'Rye-Regular', 'Ultra-Regular', 'Chonburi-Regular', 'OldStandard-Bold', 'StardosStencil-Bold', 'UnifrakturCook-Bold']
PAIRS = [('red', 'white'), ('cream', 'black'), ('black', 'white'), ('yellow', 'black'), ('teal', 'white'), ('pink', 'black'), ('white', 'red'), ('orange', 'black'), ('old', 'blue'), ('blue', 'white'), ('kraft', 'black'), ('white', 'black'), ('sky', 'black')]


def ransom(word, size, seed, pairs=None, fonts=None):
    """Cut-out letters, each from a different page. Gives a list of (sprite, x, y, turn) around 0, 0."""
    rng = rng_of('ransom', word, seed); fonts, pairs = fonts or LOUD, pairs or PAIRS; out, x, last = [], 0., None
    order = [pairs[i] for i in rng.permutation(len(pairs))]; fo = [fonts[i] for i in rng.permutation(len(fonts))]
    for i, c in enumerate(word):
        if c == ' ': x += size * .34; continue
        pair = order[i % len(order)]; f = fo[i % len(fo)]; s = size * rng.uniform(.86, 1.1)
        if c.isalpha() and f.startswith('Unif') : c = c.lower() if rng.random() < .5 else c
        k = ink_of(c, f, s); ys, xs = np.where(k > .05); k = k[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; z = size * .74 * S / k.shape[0] if c.isalpha() else 1.
        k = cv2.resize(k, None, fx=z, fy=z, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC); z = min(1, size * .98 * S / k.shape[1]); k = cv2.resize(k, None, fx=z, fy=1, interpolation=cv2.INTER_AREA) if z < 1 else k
        p = px(size * rng.uniform(.09, .15)); q = px(size * rng.uniform(.08, .14)); h, w = k.shape[0] + 2 * q, k.shape[1] + 2 * p; im = sheet_of(pair[0], h, w, (seed, i, word), 1., .4).astype(np.float32)
        if rng.random() < .22: im *= (1 - .1 * (np.sin(np.arange(w) * 2 * np.pi / (9 * S)) > 0))[None, :, None]
        K = np.zeros((h, w), np.float32); K[q:q + k.shape[0], p:p + k.shape[1]] = np.clip(k, 0, 1); im = im * (1 - K[..., None]) + np.array(INK[pair[1]], np.float32) * K[..., None]
        quad = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32) + rng.uniform(0, 1, (4, 2)) * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * size * .07 * S
        m = np.zeros((h * 2, w * 2), np.uint8); cv2.fillPoly(m, [(quad * 2).astype(np.int32)], 255, cv2.LINE_AA); a = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        sp = Sprite(np.clip(im, 0, 255).astype(np.uint8), a, shadow=(.42, 5, 4, 6), lift=.7, seed=(seed, i)); out.append([sp, x + w / S / 2, rng.normal() * size * .045, rng.uniform(-6, 6)]); x += w / S - size * .035
    return [(s, a - x / 2, b, t) for s, a, b, t in out], x


# ---- small things ------------------------------------------------------------------------

def tape(w, seed, color=(226, 204, 150), h=30, see=.72, pattern=None):
    rng = rng_of('tape', seed); H, W = px(h), px(w); im = np.ones((H, W, 3), np.float32) * np.array(PAPER.get(color, color), np.float32); X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    if pattern == 'stripe': im[((X + Y) // (7 * S)) % 2 == 0] = im[((X + Y) // (7 * S)) % 2 == 0] * .4 + 255 * .6
    if pattern == 'dots': im[((X % (12 * S) - 6 * S) ** 2 + (Y % (12 * S) - 6 * S) ** 2) < (2.6 * S) ** 2] = (250, 246, 236)
    if pattern == 'check': im *= (1 - .16 * ((X // (6 * S)) % 2) - .16 * ((Y // (6 * S)) % 2))[..., None]
    im *= (1 + noise(rng, H, W, 30 * S, 3) * .07 + .05 * np.cos(X / (17 * S)))[..., None]; z = (np.arange(H) % (4.4 * S)) / (4.4 * S); z = np.abs(z - .5) * 2 * 4 * S
    l, r = z + wave(rng, H, [(1.2 * S, 8)]) + 2, W - z - 2 + wave(rng, H, [(1.2 * S, 8)])
    return Sprite(np.clip(im, 0, 255).astype(np.uint8), np.clip(X - l[:, None], 0, 1) * np.clip(r[:, None] - X, 0, 1) * see, shadow=(.2, 3, 2, 3), lift=.5, seed=seed)


def scribble(points, color='red', width=5, seed=0, closed=False, rough=1.):
    """A crayon or marker line through points (film pixels around 0, 0)."""
    rng = rng_of('scribble', seed); P = np.array(points, np.float32); n = max(60, int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() * 1.2)); t = np.linspace(0, len(P) - 1, n)
    from scipy.interpolate import CubicSpline
    C = CubicSpline(np.arange(len(P)), P, bc_type='periodic' if closed and np.allclose(P[0], P[-1]) else 'natural')(t); C += np.stack([wave(rng, n, [(1.6 * rough, 30), (.5 * rough, 6)]) for _ in range(2)], 1)
    pad = width * 2 + 8; lo = C.min(0) - pad; W, H = (C.max(0) + pad - lo); m = np.zeros((px(H) + 2, px(W) + 2), np.float32); wid = width * (1 + wave(rng, n, [(.22, 40), (.1, 7)]))
    for i in range(n - 1):
        cv2.line(m, tuple(((C[i] - lo) * S * 8).astype(int).tolist()), tuple(((C[i + 1] - lo) * S * 8).astype(int).tolist()), 1., max(1, px(wid[i])), cv2.LINE_AA, 3)
    g = noise(rng, *m.shape, 2.2 * S, 2); m = np.clip(cv2.GaussianBlur(m, (0, 0), .7) * (1.05 + g * .9 * rough), 0, 1) * .93
    im = np.ones((*m.shape, 3), np.uint8) * np.array(INK.get(color, color), np.uint8); sp = Sprite(im, m, shadow=(0, 0, 0, 0), seed=seed); mid = (lo + (C.max(0) + pad)) / 2; sp.at = tuple(mid); return sp


def rubber(text, size=34, color='red', seed=0, font='SpecialElite-Regular', box=True):
    """A rubber stamp mark, patchy like real ink."""
    k = ink_of(text, font, size, space=2, align='center'); ys, xs = np.where(k > .05); k = k[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; p = px(size * .42); k = cv2.copyMakeBorder(k, p, p, p, p, cv2.BORDER_CONSTANT, value=0)
    if box: cv2.rectangle(k, (3, 3), (k.shape[1] - 4, k.shape[0] - 4), 1., px(2.6))
    rng = rng_of('rubber', seed, text); n = noise(rng, *k.shape, 16 * S, 4) + .5 * noise(rng, *k.shape, 2.5 * S, 2); k = np.clip(cv2.GaussianBlur(k, (0, 0), .8) * np.clip(1.15 + n * 1.3, .1, 1), 0, 1) * .84
    return Sprite(np.ones((*k.shape, 3), np.uint8) * np.array(INK[color], np.uint8), k, shadow=(0, 0, 0, 0), seed=seed)


def postmark(top, mid, size=150, color='black', seed=0, lines=True):
    R = px(size / 2); H, W = 2 * R + 8, 2 * R + 8 + (px(size * 1.5) if lines else 0); k = np.zeros((H, W), np.float32); c = (R + 4, R + 4)
    for r, t in ((R - 2, 3), (int(R * .62), 2)): cv2.circle(k, c, r, 1., px(t * .8), cv2.LINE_AA)
    f = font_of('CutiveMono-Regular', size * .125); big = Image.new('L', (H, H), 0); n = len(top)
    for i, ch in enumerate(top):
        a = -90 + (i - (n - 1) / 2) * min(21, 300 / max(1, n)); g = Image.new('L', (H, H), 0); ImageDraw.Draw(g).text((H / 2, H / 2 - R * .8), ch, font=f, fill=255, anchor='mm'); big = Image.fromarray(np.maximum(np.asarray(big), np.asarray(g.rotate(-(a + 90), Image.BICUBIC))))
    k[:, :H] = np.maximum(k[:, :H], np.asarray(big, np.float32) / 255); im = np.zeros((H, H, 3), np.uint8); write(im, mid, c[0], c[1], 'CutiveMono-Regular', size * .135, 'white', align='center', leading=1.0); k[:, :H] = np.maximum(k[:, :H], im[..., 0] / 255.)
    if lines:
        X = np.arange(W - 2 * R)
        for i in range(6):
            y = c[1] + (i - 2.5) * R * .3; pts = np.stack([X + 2 * R + 2, y + np.sin(X / (15. * S)) * 3.4 * S], 1).astype(np.int32); cv2.polylines(k, [pts], False, 1., px(1.9), cv2.LINE_AA)
    rng = rng_of('pm', seed, mid); k = np.clip(k * np.clip(1.05 + 1.5 * (noise(rng, H, W, 22 * S, 4) + .4 * noise(rng, H, W, 2.5 * S, 2)), .05, 1), 0, 1) * .8
    return Sprite(np.ones((H, W, 3), np.uint8) * np.array(INK[color], np.uint8), k, shadow=(0, 0, 0, 0), seed=seed)


def pin(color='red', size=22):
    n = px(size); k = 3; im = np.zeros((n * k, n * k, 3), np.float32); X, Y = np.meshgrid(np.linspace(-1, 1, n * k), np.linspace(-1, 1, n * k)); d = np.hypot(X, Y); c = np.array(PAPER.get(color, color), np.float32)
    im[:] = c; im *= np.clip(1.1 - .55 * np.hypot(X + .35, Y + .35), .35, 1.2)[..., None]; im += (np.exp(-((X + .38) ** 2 + (Y + .42) ** 2) / .03) * 190)[..., None]; a = np.clip((.94 - d) * n * k / 3, 0, 1)
    return Sprite(cv2.resize(np.clip(im, 0, 255), (n, n), interpolation=cv2.INTER_AREA).astype(np.uint8), cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32), shadow=(.55, 4, 7, 9), lift=.8)


def staple(size=34):
    w, h = px(size), px(6); im = np.zeros((h, w, 3), np.float32) + np.array((186, 186, 190)); im *= (1.25 - .7 * np.linspace(0, 1, h))[:, None, None]; return Sprite(np.clip(im, 0, 255).astype(np.uint8), np.ones((h, w), np.float32), shadow=(.5, 2, 1, 2), lift=.4)
