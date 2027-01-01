"""Checks that the film says the prose word for word, in order, and how long each piece stays up. python tools/words.py <file with the prose>"""
import sys, re, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent)); import story, film
said = []
def say(self, text, x, y, at, *a, **k): u = k.get('until'); said.append((self.at(at), self.t1 if u is None else self.at(u), text)); return self
film.Page.say = say; film.Page.loud = lambda self, word, x, y, at, *a, **k: say(self, word, x, y, at)
for m in ('fill', 'hero', 'cut', 'group', 'moving', 'put'): setattr(film.Page, m, lambda self, *a, **k: self)
for f in ('stick', 'rip', 'sheet', 'scrap', 'bloom', 'halves', 'shape_of', 'eyes', 'date_mark', 'pile', 'doll', 'wall'): setattr(story, f, lambda *a, **k: None)
for n in story.NAMES: b0, b1, kw, f = story.MAKE[n]; f(film.Page(n, b0, b1, **kw))
norm = lambda s: re.sub(r'\s+', ' ', s.replace('\n', ' ')).strip()
out = norm(' '.join(t for _, _, t in said)); out = re.sub(r'\bLOVE, then', 'love, then', out); out = re.sub(r'f a l l \.', 'fall.', out)
want = norm(open(sys.argv[1], encoding='utf8').read()); a, b = out.lower().split(), want.lower().split()
import difflib
bad = [(t, a[i:j], b[k:l]) for t, i, j, k, l in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if t != 'equal']; print('words', len(a), 'prose', len(b), 'differences', bad)
case = [(x, y) for x, y in zip(out.split(), want.split()) if x != y and x.lower() == y.lower()]; print('capitals that differ', case)
short = [(round(e - s, 1), len(t.split()), t.replace('\n', ' ')) for s, e, t in said if e - s < .9 + .22 * len(t.split())]; print('up for a short time', short)
