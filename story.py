"""The film, page by page. Numbers of photos are the ones on the contact sheets. Times are beats from the start of each page.

The words are the author's own and are never changed.
"""
import cv2
import numpy as np
import paper as P
from film import Page, PICS, WORK, art, cut_out, ink_cut, HERE, W, H
from paper import S, px

CUTS = WORK / 'cut'

NAMES, MAKE = [], {}
DATES = [(2, 1120, 930, -5, 'hot'), (150, 1400, 968, 3, 'cobalt'), (360, 1690, 925, -4, 'hot')]  # one picture from each part of the years
LOCK = [15, 33, 36, 39, 46, 349, 7, 138]  # pictures of a phone's lock screen
P.PAIRS = [('navy', 'rose'), ('white', 'navy'), ('hot', 'white'), ('powder', 'navy'), ('cobalt', 'blush'), ('night', 'hot'), ('blush', 'cobalt'), ('rose', 'night')]
MIX = ('girl', 'boy', 'two:navy,rose', 'girl', 'tone:coral', 'boy', 'two:navy,powder', 'girl', 'tone:cyan')
DARK = ('tone:coral', 'girl', 'tone:cyan', 'two:night,blush', 'tone:rose')


def page(n, b0, b1, **kw):
    def deco(f):
        NAMES.append(n); MAKE[n] = (b0, b1, kw, f); return f
    return deco


def pages(only=None):
    out = {}
    for n in NAMES:
        if only is None or n in only:
            b0, b1, kw, f = MAKE[n]; p = Page(n, b0, b1, **kw); f(p); out[n] = p
    return out


# ---- helpers -----------------------------------------------------------------------------

def sheet(p, color='cream', w=1860, h=1026, x=960, y=540, deg=.8, scan=None, sides='trbl', holes=None, folds=1, rules=None, tint=None, stain=.35, rough=1.3, at=None, **kw):
    """The ripped-out page that a scene is pasted on."""
    if scan: im = scan_of(scan, w, h, tint, **kw)
    else: im = P.sheet_of(color, px(h), px(w), (p.seed, x), 1.2, stain)
    f = im.astype(np.float32)
    if rules == 'lines':
        for i, yy in enumerate(range(px(120), im.shape[0], px(44))): f[yy:yy + 2] = f[yy:yy + 2] * .55 + np.array((120, 160, 196)) * .45
        f[:, px(150):px(150) + 3] = f[:, px(150):px(150) + 3] * .4 + np.array((214, 96, 96)) * .6
    if rules == 'grid':
        for yy in range(px(20), im.shape[0], px(34)): f[yy:yy + 2] = f[yy:yy + 2] * .72 + np.array((110, 150, 170)) * .28
        for xx in range(px(20), im.shape[1], px(34)): f[:, xx:xx + 2] = f[:, xx:xx + 2] * .72 + np.array((110, 150, 170)) * .28
    sp = P.torn(P.worn(np.clip(f, 0, 255).astype(np.uint8), p.seed, folds), (p.seed, 'sheet', x), sides, rough, 1.2, lift=1.3, shadow=(.55, 14, 10, 16))
    if holes:
        X, Y = np.meshgrid(np.arange(sp.a.shape[1]), np.arange(sp.a.shape[0])); pad = (sp.a.shape[0] - px(h)) // 2
        for i in range(7):
            cx, cy = pad + px(34), pad + px(h * (i + .7) / 7.4); sp.a *= np.clip(np.hypot(X - cx, Y - cy) - px(13) + .5, 0, 1)
    p.put(sp, x, y, deg, at); return p


def scan_of(name, w, h, tint=None, box=None, turn=0, fade=0., k=1., tile=0, look=None):
    if tile:  # wallpaper: repeat it as a mirror image, so that the pattern stays small and has no seams
        im = art(name, w=w / tile, box=box, turn=turn); nx, ny = int(np.ceil(px(w) / im.shape[1])), int(np.ceil(px(h) / im.shape[0])); im = np.vstack([np.hstack([im[::-1 if j % 2 else 1, ::-1 if i % 2 else 1] for i in range(nx)]) for j in range(ny)])[:px(h), :px(w)].astype(np.float32)
    else: im = art(name, h=h, w=w, box=box, turn=turn).astype(np.float32)
    if tint is not None: c = np.array(P.PAPER.get(tint, tint), np.float32) / 255; g = im.mean(2, keepdims=True); im = (im * (1 - k) + g * k) * c * 1.12
    if fade: im = im * (1 - fade) + np.array((236, 220, 188)) * fade
    im = np.clip(im, 0, 255).astype(np.uint8); return P.grade(im, look) if look else im


def scrap(name, w, h, seed, sides='trbl', rough=1., **kw):
    return P.torn(P.worn(scan_of(name, w, h, **kw), seed, 0), (seed, name), sides, rough)


def whole(name, h, seed=0, lift=1., box=None, perf=False, **kw):
    """A card, stamp or label as it is."""
    im = scan_of(name, h * art(name, box=box).shape[1] / art(name, box=box).shape[0], h, box=box, **kw); a = P.perforated(*im.shape[:2]) if perf else np.ones(im.shape[:2], np.float32); return P.Sprite(im, a, shadow=(.42, 8, 7, 10), lift=lift, seed=seed)


def bloom(name, h, seed=0, look=None):
    """A flower or butterfly that already has a cut-out edge."""
    im = cv2.imread(str(HERE / 'art' / 'cut' / (name + '.webp')), cv2.IMREAD_UNCHANGED); im = im if im.shape[2] == 4 else np.dstack([im, np.full(im.shape[:2], 255, np.uint8)]); k = h * S / im.shape[0]; im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC); rgb = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2RGB)
    return P.Sprite(P.grade(rgb, look) if look else rgb, im[..., 3].astype(np.float32) / 255, shadow=(.44, 9, 8, 11), seed=seed)


def stick(p, name, h, x, y, deg=0, at=0, k=.9, z=0, look=None, until=None):
    """A stamp, card, label or flower from a museum, pasted whole."""
    sp = bloom(name, h, p.seed + len(p.things), look); p.cover += p.mask(x, y, sp.w, sp.h, deg); p.keep(x, y, sp.w * .84, sp.h * .84, deg, k); p.put(sp, x, y, deg, at, z=z, until=until); return p


def rip(p, name, w, h, x, y, deg=0, at=0, k=.9, z=0, until=None, **kw):
    """A piece ripped out of an old print."""
    sp = scrap(name, w, h, p.seed + len(p.things), **kw); p.cover += p.mask(x, y, w, h, deg); p.keep(x, y, w * .84, h * .84, deg, k); p.put(sp, x, y, deg, at, z=z, until=until); return p


def shape_of(i, h, color, seed, model='human', look=None):
    """Only the outline of someone, cut from plain paper."""
    s = cut_out(i, h, seed, model=model, border=1, eps=h / 420, close=3); pad = 0; hh, ww = s.a.shape; im = P.sheet_of(color, hh, ww, seed, 1.3, .3) if not look else P.dots(s.rgb, *look, 7, seed); return P.Sprite(im, s.a, shadow=(.5, 11, 10, 14), lift=.2, seed=seed)


def eyes(i, w, h, seed, look='bw', k=0, up=.4):
    """A torn strip with only the eyes of photo i."""
    from film import photo
    f = PICS[i]['faces']; im = photo(i); ih, iw = im.shape[:2]
    if f: a = max(f, key=lambda b: b[2] * b[3]) if not k else sorted(f, key=lambda b: -b[2] * b[3])[min(k, len(f) - 1)]; fo = (a[0] + a[2] / 2, a[1] + a[3] * up); zoom = iw * 1. / (a[2] * iw * 1.25)
    else: fo, zoom = (.5, .5), 1.
    z = max(1., zoom * (w / iw) / max(w / iw, h / ih)); a = P.crop(im, w, h, fo, z); a = P.dots(a, *look[5:].split(','), 6, seed) if look.startswith('dots:') else P.grade(a, look); return P.torn(a, (seed, i), 'tb', .8)


def date_mark(i, seed=0, color='red', size=30):
    from film import DATE, MONTH
    d = DATE(i); return P.rubber(f'{MONTH[int(d[1])].upper()} {int(d[2])} {d[0]}', size, color, seed)


def loop(w, h, color='red', width=6, seed=0):
    t = np.linspace(-.3, 2 * np.pi + .5, 14); return P.scribble([(w / 2 * np.cos(a) * (1 + .03 * k / 5), h / 2 * np.sin(a) * (1 + .02 * k / 5)) for k, a in enumerate(t)], color, width, seed)


def line(x0, y0, x1, y1, color='red', width=6, seed=0, bend=14):
    r = P.rng_of('line', seed); t = np.linspace(0, 1, 5); return P.scribble([(x0 + (x1 - x0) * a + r.normal() * bend * (0 < a < 1), y0 + (y1 - y0) * a + r.normal() * bend * (0 < a < 1)) for a in t], color, width, seed)


def mark(p, sp, x, y, at, deg=0): return p.put(sp, x + getattr(sp, 'at', (0, 0))[0], y + getattr(sp, 'at', (0, 0))[1], deg, at)


def pile(p, ids, x, y, h, first, last, kind='print', looks=MIX, turn=2.6, flip=False, ratio=None, end=None, low=.78):
    """Many photos in one place: each new one lands on top of the last, on the beat."""
    ids = sorted(ids, key=lambda i: (i == end, PICS[i]['w'] > PICS[i]['h'])); n = len(ids); when = np.linspace(first, last, n) if n > 1 else [first]; r = P.rng_of('pile', p.seed, x, y); side = 1
    if n > 1 and (last - first) / (n - 1) < .49: print('page', p.n, 'pile is too fast', round((last - first) / (n - 1), 2))
    for j, i in enumerate(ids):
        q = PICS[i]['w'] / PICS[i]['h']; wide = q > 1; side = -side; kw = dict(color='blush' if j % 3 == 2 else 'white', border=13) if kind in ('print', 'deckle') else {}
        p.hero(i, kind, x + r.uniform(-9, 9), y + r.uniform(-7, 7), h * (low if wide and not ratio else 1), side * r.uniform(.3, 1) * turn + (180 if flip else 0), round(when[j] * 2) / 2, ratio=ratio or float(np.clip(q, 1.2, 1.36) if wide else np.clip(q, .72, .84)), look=looks[0] if i == end else looks[j % len(looks)], **kw)
    return p


def doll(p, i, x, y, h, deg=0, at=0, look='girl', color='white', until=None, z=1, border=8, model='human', flip=False):
    """Someone cut out with scissors, h pixels tall from head to foot."""
    model = 'clean' if (CUTS / f'{i:03d}-clean.png').exists() else model; m = cv2.imread(str(CUTS / f'{i:03d}-{model}.png'), 0); n, lb, st, _ = cv2.connectedComponentsWithStats((m > 120).astype(np.uint8)); k = 1 + int(np.argmax(st[1:, 4])); a, b, c, d = st[k][:4]; H0, W0 = m.shape; e = .012
    return p.cut(i, x, y, h, deg, at, flip, until=until, z=z, look=look, color=color, border=border, model=model, part=(max(0, a / W0 - e), max(0, b / H0 - e), min(1, (a + c) / W0 + e), min(1, (b + d) / H0 + e)))


def wall(p, i, look, at=None, w=1900, h=1060, deg=.5, focus=None, zoom=1.):
    """One photo, ripped out large, as the page itself."""
    return p.hero(i, 'torn', 960, 540, h, deg, at, ratio=w / h, look=look, focus=focus, zoom=zoom, rough=1.5)


# ---- the film ----------------------------------------------------------------------------

@page(0, -8.3, 0, ground='cobalt')
def title(p):
    p.cam = ((960, 540, 1.0), (960, 540, 1.035))
    sheet(p, 'rose', 1640, 930, 960, 540, -1.2)
    p.put(bloom('poppy', 840), 1560, 585, 9); p.put(bloom('stamp-golden-gate-pink-1923', 200), 300, 860, -8)
    p.loud('LOVE', 700, 330, 1.3, 270, -2, seed=5); p.loud('is', 1205, 350, 3.3, 160, 4, seed=10); p.loud('VIOLENT', 890, 690, 4.8, 250, 1.2, step=.35, seed=17)


@page(1, 0, 24, ground='navy')
def bench(p):
    p.cam = ((960, 540, 1.0), (1000, 535, 1.05))
    sheet(p, 'ice', rules='lines', holes=True, sides='trb', deg=-.6)
    p.say('Imagine for a moment,', 490, 260, 0, 'fell', 82, -2, until=9)
    p.say('that you are sitting\non a school bench,', 480, 520, 3, 'type', 62, 1, until=9, mark=('school bench', 'rose'))
    p.hero(82, 'torn', 1370, 530, 800, 2, 0, 1.12, focus=(.52, .5))
    p.say('your life is one of\ncontentment,', 470, 300, 9, 'note', 112, -1.5, until=17.5)
    p.say('you are happy with\nyour situation,', 490, 620, 13, 'fell', 80, 1, until=17.5)
    p.say('and things are going\nsmoothly in your\nday to day.', 480, 500, 17.5, 'type', 68, -1)
    stick(p, 'stamp-locomotive-blue-1869', 190, 230, 900, 7, 9)
    pile(p, [81, 166, 59, 164, 165, 118, 34, 175, 119, 35, 192, 37, 202, 174, 236, 241, 191, 423, 413, 20, 56, 172, 83, 173], 1370, 535, 830, 9, 23)


@page(2, 24, 33, ground='night')
def figure(p):
    p.cam = ((960, 540, 1.02), (1060, 560, 1.1))
    wall(p, 264, 'two:night,powder')
    p.say('Then in this instance,', 470, 190, 0, 'type', 66, -1.6); p.say('you see a figure', 450, 370, 2.5, 'fell', 104, 1); p.say('walking towards you.', 480, 900, 5, 'ital', 96, -1.2)
    for k, (h, x, y, c) in enumerate([(170, 850, 560, 'cyan'), (260, 980, 580, 'rose'), (380, 1140, 620, 'cobalt'), (540, 1350, 670, 'magenta'), (800, 1640, 660, 'hot')]): doll(p, 262, x, y, h, [1, -1][k % 2], [0, 1, 2, 3.5, 5][k], 'flat:' + c, border=5)


@page(3, 33, 44, ground='night')
def heat(p):
    p.cam = ((960, 540, 1.0), (1060, 520, 1.08))
    wall(p, 263, 'tone:coral')
    p.say('In the blazing heat', 530, 200, 0, 'display', 98, -2, paper='blush', ink='hot'); p.say('amidst the mirage,', 480, 400, 3, 'ital', 96, 1.5); p.say('this vague figure\nmarches on.', 480, 850, 5.5, 'type', 74, -1)
    doll(p, 262, 1180, 620, 300, 1, 1, 'flat:cyan', until=5.5, border=5); doll(p, 262, 1280, 660, 660, -1, 5.5, 'flat:cyan', border=6)
    pile(p, [265, 266, 254, 420, 343, 344, 152, 258, 267], 1660, 270, 400, 1, 10, looks=('girl', 'two:navy,rose', 'girl', 'two:navy,powder'))


@page(4, 44, 64, ground='cobalt')
def details(p):
    p.cam = ((960, 540, 1.0), (960, 530, 1.04)); p.punch(17, 20, 640, 660, 1.3, 1.3, 1290, 660)
    sheet(p, scan='wallpaper-pink-scroll-1890', deg=.7, box=(.08, .05, .9, .95), tile=3, look='two:hot,blush')
    p.say('As it draws nearer,\nyou begin to work out', 490, 300, 0, 'type', 66, -1, until=7.5); p.say('the details of\nthe figure,', 470, 680, 3, 'fell', 124, 1.2, until=7.5, mark=('details', 'rose'))
    pile(p, [406, 412, 447, 444, 482, 483, 485, 494, 495, 497, 499, 503, 512, 514], 1390, 540, 880, 0, 7)
    sheet(p, 'powder', deg=-.6, at=7.5)
    p.say('it is a', 480, 280, 7.5, 'ital', 130, -3, until=11); p.loud('woman', 960, 610, 8, 325, 1, step=.25, until=11, seed=4)
    p.say('who walks amusingly in a', 535, 150, 11, 'type', 62, -1); p.say('funny little strut.', 1455, 165, 13.5, 'display', 96, 1.5)
    for k, i in enumerate([370, 484, 424, 411, 430, 501, 429, 518]): doll(p, i, 178 + k * 223, 690 + [0, 12][k % 2], [680, 670, 700, 620, 600, 640, 700, 680][k], [-3, 3][k % 2], 11 + k * .5, ['girl', 'flat:hot', 'girl', 'flat:cyan', 'girl', 'flat:rose', 'girl', 'flat:cobalt'][k])


@page(5, 64, 78, ground='night')
def eyes_page(p):
    p.cam = ((960, 540, 1.0), (960, 540, 1.04))
    for k, (i, look, y, d, up) in enumerate([(203, 'tone:coral', 185, -1, .35), (126, 'tone:cyan', 545, .8, .4), (492, 'tone:rose', 905, -.8, .36)]): p.put(eyes(i, 1990, 340, 90 + k, look, up=up), 960, y, d, [0, 1.5, 3][k])
    p.say('And as she is within your range,', 960, 365, 0, 'type', 78, -1, until=7); p.say('you lock eyes with her,', 960, 725, 3, 'fell', 124, 1, until=7)
    sheet(p, 'rose', deg=-.7, at=7)
    p.moving(307, 1350, 540, 940, 2, 7, 1.9); p.say('and she\nsmiles.', 440, 300, 7.5, 'display', 170, -2, paper='powder')
    pile(p, [42, 246, 251, 402, 449, 480, 481, 376, 2, 303], 440, 770, 480, 8.5, 13.5)


@page(6, 78, 88, ground='cobalt')
def change(p):
    p.cam = ((960, 540, 1.0), (1000, 540, 1.05))
    sheet(p, 'blush', deg=.8, rules='grid')
    p.say('You then feel', 400, 180, 0, 'type', 84, -2); p.say('imminent', 420, 350, 1.5, 'ital', 136, 1.5); p.loud('CHANGE', 490, 580, 3, 170, -1.5, step=.35, seed=8); p.say('within you.', 400, 850, 6.5, 'fell', 120, 1)
    rip(p, 'heart_two_views_colour', 290, 350, 830, 860, 4, 6.5, box=(.52, .07, .99, .98))
    pile(p, [10, 14, 45, 67, 193, 210, 219, 255, 274, 351, 388, 450, 195, 104, 435, 470, 221, 505], 1400, 540, 890, .5, 9.5)


@page(7, 88, 104, ground='night')
def beautiful(p):
    p.cam = ((960, 540, 1.0), (1040, 520, 1.05))
    sheet(p, 'powder', deg=-.8)
    p.say('Somehow you feel', 440, 230, 0, 'type', 76, -2, until=5); p.say('as if she was', 430, 450, 2, 'fell', 116, 1.4, until=5)
    doll(p, 472, 1330, 560, 920, 0, .5, until=11); doll(p, 472, 1060, 580, 900, 0, 5, 'flat:hot', z=0); doll(p, 472, 1620, 580, 900, 0, 6, 'flat:cobalt', z=0)
    p.say('the most\nbeautiful\nperson', 440, 440, 5, 'display', 146, -2, leading=.96, paper='ice', ink='hot'); p.say('you have ever seen.', 450, 880, 9, 'ital', 100, 1)
    sheet(p, 'rose', deg=.8, at=11)
    pile(p, [425, 428, 139, 493, 415, 477, 523, 421, 409, 403], 1360, 540, 900, 11, 15.5)


@page(8, 104, 122, ground='navy')
def never_before(p):
    p.cam = ((940, 540, 1.0), (1000, 540, 1.05))
    sheet(p, scan='decorated_paper_scattered_flowers', deg=.8, look='two:cobalt,blush')
    p.say('And you feel\nsomething', 430, 320, 0, 'ital', 130, -2, until=6); p.say('you have\nnever felt\nbefore.', 440, 480, 6, 'fell', 166, 1.5, leading=.98, mark=('never felt', 'rose'))
    p.put(bloom('pink-poppy', 460), 800, 860, 14, 9, z=1)
    pile(p, [48, 136, 8, 21, 9, 47, 70, 71, 72, 137, 310, 311, 405, 454, 455, 439, 490, 479, 98, 51, 488, 464, 478, 400], 1380, 540, 870, 0, 17, end=488)


@page(9, 122, 130, ground='night')
def contingent(p):
    p.cam = ((960, 540, 1.0), (960, 560, 1.05))
    sheet(p, 'cobalt', deg=-.8)
    p.say('Even though this event', 960, 125, 0, 'type', 84, -1.2); p.say('is totally contingent.', 960, 308, 3, 'fell', 130, 1)
    for k, (n, x, y, d) in enumerate([('card-ace-of-hearts-1858', 330, 760, -15), ('card-king-of-hearts-1858', 960, 700, 0), ('card-queen-of-hearts-ballerina', 1590, 760, 15)]): stick(p, n, 560, x, y, d, k)
    pile(p, [11, 12, 13, 16, 17, 18, 19], 645, 715, 540, .5, 6.5, turn=1.5, ratio=.7); pile(p, [22, 23, 29, 30, 31, 438, 25], 1275, 715, 540, 1, 7, turn=1.5, ratio=.7)


@page(10, 130, 142, ground='night')
def attack(p):
    p.cam = ((960, 540, 1.02), (960, 520, 1.1))
    sheet(p, scan='vesuvius_midnight', deg=1, folds=1, rough=2, box=(.02, .03, .98, .97), look='two:night,coral')
    p.say('It is here where a fundamental', 960, 160, 0, 'type', 80, -1.4); p.loud('ATTACK', 960, 440, 3, 300, -1.5, seed=12)
    p.say('on your reality', 500, 750, 5, 'dark', 120, 1.5); p.say('is launched.', 520, 940, 7, 'display', 120, -2, paper='hot', ink='white')
    pile(p, [125, 131, 132, 133, 168, 169, 170, 6, 111, 112, 167, 43, 44, 68, 69, 113], 1400, 808, 375, .5, 11.5, looks=DARK, turn=4, end=69)


@page(11, 142, 157, ground='navy')
def changes(p):
    p.cam = ((960, 540, 1.0), (1000, 540, 1.05))
    sheet(p, 'rose', deg=-.8)
    p.moving('IMG_1125.MP4', 1310, 540, 640, 1.5, 0, 4.2, 0., until=8)
    p.say('Your whole\nlife changes', 430, 260, 0, 'fell', 136, -1.6); p.say('at that moment,', 430, 530, 4, 'type', 84, 1.4); p.say('but you do not\nknow it yet.', 430, 810, 7, 'note', 140, -1.2)
    pile(p, [40, 41, 52, 53, 55, 57, 58, 60, 61, 62, 63, 64, 73], 1350, 540, 860, 8, 14.5, end=57)


@page(12, 157, 177, ground='cobalt')
def past(p):
    p.cam = ((960, 540, 1.0), (960, 530, 1.05)); p.punch(16.5, 20, 1387, 380, 1.8)
    sheet(p, scan='calendar-page-february-1879', deg=.7, turn=1, box=(.06, .04, .94, .96), look='two:navy,powder', fade=.3)
    p.say('You spontaneously\nperceive', 440, 240, 0, 'type', 76, -1.4, until=9.5); p.say('that your\nentire past', 440, 590, 3.5, 'fell', 150, 1.5, until=9.5, leading=.96)
    pile(p, [346, 416, 469, 467, 466, 431, 458, 432, 468, 465, 442, 459, 476, 460, 426, 427, 424], 1390, 540, 860, .5, 8.5, looks=('girl', 'two:navy,blush', 'girl', 'two:navy,rose'))
    sheet(p, 'navy', deg=-.7, at=9.5)
    p.group([2, 42, 94, 106, 127, 147, 163, 206, 227, 303, 316, 360], 'block', 1340, 540, 920, 1.5, 10, cols=4, looks=['girl', 'two:navy,rose', 'girl', 'two:navy,powder', 'girl'])
    p.say('has led up to', 410, 360, 9.5, 'ital', 124, -2); p.say('these unique\nmoments.', 430, 660, 12, 'display', 112, 1, leading=1.)


@page(13, 177, 201, ground='night')
def whole_self(p):
    p.cam = ((960, 540, 1.0), (940, 540, 1.05))
    sheet(p, 'rose', deg=-.8)
    p.say('You gather up the\ncourage to tell yourself', 480, 260, 0, 'type', 60, -1.5, until=12); p.say('that your life was\nnot whole without\nthis person,', 450, 650, 5, 'fell', 104, 1.2, until=12, mark=('not whole', 'powder'))
    pile(p, [109, 110, 146, 147, 148, 149, 121, 122, 123, 124, 127, 128, 129, 130, 154, 155, 348, 53, 440, 441, 419], 1400, 540, 880, 0, 11.5, end=127)
    sheet(p, 'night', deg=.6, at=12)
    halves(p, 153, 1370, 540, 980, 12, until=18); halves(p, 153, 1370, 540, 980, 18, ('coral', 'cyan'), 20, 0); halves(p, 153, 1370, 540, 980, 20, step=0)
    p.say('and here you question', 450, 240, 12, 'ital', 90, -1.6); p.say('the unification\nof your', 430, 490, 15, 'type', 90, 1); p.loud('\u201cself\u201d.', 500, 800, 18, 185, -1.5, seed=6)


def halves(p, i, x, y, h, at, inks=('cyan', 'coral'), until=None, step=1):
    """One portrait torn down the middle: one half blue, one half pink."""
    from film import cropped
    w = h * .8; a, _ = cropped(i, w, h, 1.5); m = a.shape[1] // 2
    p.put(P.torn(P.grade(a, 'tone:' + inks[0])[:, :m + px(16)], 51, 'r', 1.8, 1.6), x - w / 4 - 34, y + 14, -2.5, at, z=1, until=until); p.put(P.torn(P.grade(a, 'tone:' + inks[1])[:, m - px(16):], 52, 'l', 1.8, 1.6), x + w / 4 + 34, y - 20, 3, at + step, z=1, until=until)


@page(14, 201, 227, ground='cobalt')
def experience(p):
    p.cam = ((960, 540, 1.0), (1000, 540, 1.05))
    sheet(p, 'blush', deg=.8, rules='lines')
    p.say('This is precisely\nmy experience,', 440, 270, 0, 'type', 82, -1.4, until=10); p.say('love is violent\nin this sense,', 440, 660, 5, 'display', 106, 1.2, until=10, paper='hot', ink='white')
    rip(p, 'dagger_design', 190, 800, 990, 540, 3, 5, z=1, until=10)
    pile(p, [150, 151, 156, 157, 158, 159, 160, 161, 162, 163], 1470, 540, 840, 0, 9)
    sheet(p, 'night', deg=-.7, at=10)
    p.say('because it made\nme question', 440, 300, 10, 'type', 84, -1, until=17); p.say('who I was', 440, 620, 13, 'display', 160, 2, until=17, paper='powder')
    doll(p, 166, 1360, 570, 850, 0, 10, until=17); doll(p, 166, 1080, 590, 830, 0, 13, 'flat:cyan', z=0); doll(p, 166, 1640, 590, 830, 0, 14, 'flat:hot', z=0)
    sheet(p, 'powder', deg=.7, at=17)
    p.say('and how I ever\nfelt complete', 440, 290, 17, 'fell', 124, -1.2); p.say('without this\nperson.', 430, 690, 21, 'ital', 160, 1)
    pile(p, [183, 184, 185, 186, 187, 188, 189, 190, 180, 181, 175, 242], 1390, 540, 880, 17, 25)


@page(15, 227, 238, ground='night')
def violence(p):
    p.cam = ((960, 540, 1.03), (980, 540, 1.1))
    sheet(p, scan='wallpaper-floral-black-1925', deg=-1, rough=2, box=(.03, .03, .93, .95), tile=2, look='two:night,cobalt')
    p.moving(144, 1340, 440, 700, -2, 0, 1.6, look='tone:coral', until=7.5, swing=True)
    p.say('Here, violence', 430, 170, 0, 'display', 108, -2, paper='hot', ink='white'); p.say('was enacted\nagainst', 430, 410, 2.5, 'dark', 112, 1.3)
    p.say('my own perception', 460, 660, 5, 'type', 76, -1.5); p.say('of reality.', 430, 860, 7, 'fell', 150, 1.5)
    rip(p, 'skeletons_waltz', 540, 400, 1490, 835, 4, 2.5, z=1, box=(.02, .07, .97, .88), look='two:night,rose')
    pile(p, [140, 141, 142, 143, 145, 284, 378], 1340, 450, 760, 7.5, 10.5, looks=DARK, end=145)


@page(16, 238, 253, ground='cobalt')
def never_forget(p):
    p.cam = ((960, 540, 1.0), (960, 530, 1.05))
    sheet(p, 'ice', deg=.8, rules='grid', holes=True, sides='trb')
    p.say('She was the person', 460, 200, 0, 'type', 76, -1.5); p.say('I could\nnever forget', 450, 490, 3.5, 'fell', 150, 1.3, mark=('never forget', 'rose')); p.say('even after all\nthese years.', 440, 860, 7.5, 'ital', 120, -1.2)
    p.moving('IMG_1324.MP4', 1375, 440, 490, 1.5, 0, 4., .5, until=7)
    pile(p, [74, 84, 85, 79, 87, 89, 90, 91, 94, 95, 96, 98, 100, 102, 103, 106], 1420, 440, 740, 7, 14.5, end=94)
    for k, (i, x, y, d, c) in enumerate(DATES): p.put(date_mark(i, k, c, 42), x, y, d, 7.5 + k, z=2)


@page(17, 253, 276, ground='navy')
def relationship(p):
    p.cam = ((960, 540, 1.0), (980, 540, 1.05))
    sheet(p, 'rose', deg=-.8)
    p.say('Even though\nwe never had\na relationship,', 440, 350, 0, 'fell', 124, -1.4, until=9); p.say('I am certain that', 440, 800, 5.5, 'type', 82, 1.6, until=9)
    pile(p, [194, 196, 197, 198, 199, 200, 201, 204, 205, 207, 208, 209, 211, 212, 216, 217], 1400, 540, 880, .5, 8.5)
    sheet(p, scan='sheet-music-love-song-1916', deg=.6, at=9, box=(.05, .02, .95, .55), tint='powder', k=.9, fade=.15)
    flips = [(9, 'people:cobalt,hot,blush'), (12, 'people:hot,cobalt,powder'), (14, 'people:cobalt,hot,blush'), (15, 'girl'), (18, 'people:magenta,cyan,blush'), (20, 'people:cobalt,hot,blush')]   # the same print in other inks, on the beat
    for k, (b, look) in enumerate(flips): p.hero(206, 'print', 1440, 530, 900, 1.5, b, look=look, border=16, until=flips[k + 1][0] if k < len(flips) - 1 else None)
    p.say('if what I felt was not', 480, 190, 9, 'ital', 88, -1.2); p.loud('LOVE,', 520, 450, 12, 222, 1, seed=23); p.say('then I do not\nknow what is.', 440, 780, 15, 'type', 86, -1)
    rip(p, 'dictionary-page-calo-spanish-1867', 560, 330, 1035, 866, -3, 17, z=1, box=(.385, .185, .77, .34))


@page(18, 276, 290, ground='cobalt')
def upside(p):
    p.cam = ((960, 540, 1.04), (960, 540, 1.0))
    sheet(p, 'rose', deg=180.8)
    p.say('My whole life was turned', 640, 160, 0, 'type', 78, -1.4); p.loud('upside', 600, 430, 3, 200, -1.5, seed=31); p.loud('down', 600, 690, 4, 225, 181, seed=33); p.say('from that very moment.', 640, 940, 7, 'fell', 104, 1)
    p.put(bloom('stamp-upside-down-plane-1918', 420), 1500, 270, 5, 5, z=1)
    pile(p, [282, 283, 285, 286, 287, 288, 291, 294, 295, 296, 299, 300, 301, 289, 290, 292, 293], 1500, 760, 540, .5, 13, flip=True)


@page(19, 290, 304, ground='navy')
def travels(p):
    p.cam = ((940, 540, 1.0), (1000, 540, 1.05))
    sheet(p, scan='map_southeast_asia_blaeu_1635', deg=-.7, box=(.03, .05, .97, .95), tint='powder', k=.8, fade=.1)
    p.moving(359, 1340, 400, 580, 1.5, 0, 2.9, until=6)
    p.say('And throughout\nmy travels', 440, 230, 0, 'type', 84, -1.4); p.say('she was there\nalways', 430, 550, 4, 'fell', 136, 1.3); p.say('in my periphery.', 460, 880, 8, 'ital', 116, -1.5)
    stick(p, 'postcard-japan-fuji-sunset', 290, 1010, 905, -6, 2, look='two:navy,rose'); stick(p, 'stamp-columbus-fleet-blue-1893', 200, 1720, 920, 6, 3)
    pile(p, [328, 330, 331, 334, 336, 337, 340, 342, 357, 360, 361, 363, 365, 369, 370, 374], 1370, 420, 720, 6, 13.5, end=365)


@page(20, 304, 314, ground='night')
def periphery(p):
    p.cam = ((960, 540, 1.1), (960, 540, 1.0))
    sheet(p, 'cobalt', deg=.6)
    p.say('To this day', 960, 420, 0, 'type', 116, -1.6); p.say('she is in my periphery.', 960, 630, 3, 'fell', 136, 1)
    for k, (i, x, y, d) in enumerate([(15, 140, 270, -6), (33, 1790, 800, 6), (36, 1780, 260, -5), (39, 130, 830, 6), (349, 470, 262, 4), (7, 1350, 1000, -4)]): p.hero(i, 'print', x, y, 420 if i == 349 else 500, d, k * 1., border=7, color='night', look=['girl', 'tone:cyan', 'tone:coral', 'girl', 'girl', 'two:navy,rose'][k])
    pile(p, [222, 234, 237, 238, 239, 240, 392, 391, 138, 46], 960, 1000, 300, 1.5, 9); pile(p, [235, 232, 229, 49, 228, 226, 225, 224], 1160, 90, 300, 2, 9)


@page(21, 314, 322, ground='night')
def unrequited(p):
    p.cam = ((960, 560, 1.0), (1000, 580, 1.1)); p.blinds = .5
    sheet(p, scan='noir-16-spilliaert-beach-with-moon', deg=-.8, box=(.04, .05, .96, .95), look='two:night,powder')
    rip(p, 'star-chart-couple-1901', 640, 490, 1490, 280, 3, 3, box=(.03, .52, .97, .97), look='two:cobalt,blush')
    p.say('Despite being an', 500, 370, 0, 'dark', 100, -1.5); p.say('unrequited love.', 620, 590, 2.5, 'apple', 104, 1.2, ink='hot', paper='blush')
    doll(p, 340, 1420, 790, 430, 0, 0, 'two:night,powder')


@page(22, 322, 333, ground='navy')
def worth(p):
    p.cam = ((960, 540, 1.0), (1030, 530, 1.06))
    sheet(p, 'blush', deg=.8)
    p.moving(317, 1340, 530, 680, -1.5, 0, 2.1, until=7.5, swing=True)
    p.say('To me this fundamental\nattack on reality', 480, 250, 0, 'type', 62, -1.5); p.say('is worth\nhaving.', 440, 640, 5, 'fell', 176, 1.4, leading=.95, mark=('worth', 'rose'))
    p.put(bloom('tulip', 560), 955, 790, 8, 5, z=1)
    pile(p, [314, 316, 318, 319, 321, 322, 324], 1380, 540, 860, 7.5, 10.5, end=321)


@page(23, 333, 344, ground='night')
def fall(p):
    p.cam = ((960, 490, 1.08), (960, 620, 1.08))
    sheet(p, scan='noir-15-spilliaert-vertigo-staircase', deg=1, box=(.05, .05, .95, .62), look='two:night,powder')
    p.say('Truly, there is no love', 610, 170, 0, 'type', 82, -2); p.say('without the', 420, 350, 4, 'fell', 120, 2)
    rip(p, 'icarus_falling', 560, 500, 1560, 320, 5, 2, box=(.05, .02, .95, .54), look='two:navy,rose')
    for k, c in enumerate('fall.'): p.loud(c, [850, 1045, 1235, 1420, 1570][k], [420, 545, 690, 835, 935][k], 6 + k * .5, 260, [6, 12, 18, 25, 32][k], seed=50 + k, free=True)
    pile(p, [268, 269, 270, 271, 272, 273, 275, 276, 277, 278, 279, 280, 256, 257, 259, 302, 304, 305], 400, 780, 520, .5, 10, looks=DARK, turn=6)


@page(24, 344, 364, ground='night')
def pleasure(p):
    p.cam = ((960, 540, 1.0), (1000, 540, 1.05))
    sheet(p, 'rose', deg=-.8)
    p.say('The greatest pleasure\nI have had', 470, 270, 0, 'type', 66, -1.5, until=9); p.say('was liking\nher,', 430, 640, 4, 'display', 170, 1.5, until=9, paper='powder', leading=.98)
    pile(p, [353, 354, 361, 362, 375, 377, 393, 394, 396, 398, 399, 359, 395, 397, 374, 376, 360], 1390, 540, 880, .5, 8.5, end=362)
    sheet(p, 'night', w=2100, h=1240, deg=.5, at=9)
    rip(p, 'eclipse_1883', 1060, 1060, 1360, 500, 2, 9, box=(.04, .1, .96, .96), look='tone:cyan'); [doll(p, 404, 1360, 640, 1000, 0, b, look, until=e) for b, e, look in [(11, 13, 'flat:coral'), (13, 14, 'flat:powder'), (14, 15, 'flat:coral'), (15, None, 'girl')]]
    p.say('and the greatest\nviolence', 430, 240, 9.5, 'dark', 112, 1.2); p.say('I have experienced', 430, 470, 12, 'type', 70, -1.5); p.say('was loving\nher.', 430, 770, 15, 'display', 170, -1.5, paper='hot', ink='white', leading=.98)


@page(25, 364, 387.87, ground='night')
def ending(p):
    p.cam = ((960, 540, 1.0), (960, 540, 1.0))
    used = set(USED) | {88, 298, 417, 457, 474, 496} | set(LOCK); left = [i for i in sorted(PICS) if i not in used]
    best = [303, 316, 42, 127, 147, 2, 360, 226, 94, 185, 107, 187, 321, 163, 55, 328]; ids = left + best; spots = [(270, 285), (1190, 795), (730, 285), (1650, 795), (1190, 285), (270, 795), (1650, 285), (730, 795)]
    sheet(p, 'cobalt', deg=.4)
    for k, (x, y) in enumerate(spots): mine = ids[k::8]; pile(p, mine, x, y, 470, k * .25, 13.5, turn=2., low=.66)
    sheet(p, 'rose', 2300, 1400, deg=-.6, at=14, folds=2)
    p.put(bloom('cornflower', 640), 320, 620, -16, 14); p.hero(88, 'deckle', 970, 530, 760, -1.5, 14, 1.25, 1.22, (.4, .7), look='open'); p.put(P.tape(190, 4, h=40, color=(168, 208, 240)), 970, 148, -3, 14); p.put(bloom('stamp-columbus-fleet-blue-1893', 170), 1690, 260, 7, 15); p.put(date_mark(88, 3, 'navy', 46), 1665, 885, -5, 16)


def used_ids():
    """Every photo number written in the pages above, so that the ending can use the ones nobody has seen yet."""
    import re, inspect
    out = set()
    for n in NAMES[:-1]:
        code = inspect.getsource(MAKE[n][3])
        for a in re.findall(r"(?:pile\(p, |group\()\[([\d, ]+)\]", code): out |= {int(v) for v in a.split(',')}
        for a in re.findall(r"(?:hero|cut|moving|halves|doll|wall)\((?:p, )?(\d+)", code): out.add(int(a))
    return out | {370, 484, 424, 411, 430, 501, 429, 518}


USED = used_ids()
