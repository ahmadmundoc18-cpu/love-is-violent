import json, sys
from PIL import Image, ImageDraw, ImageFont
O = sys.argv[1]; rows = json.load(open(O + '/index.json', encoding='utf8'))
seen, ph = set(), []
for r in rows:
    if r['kind'] == 'photo' and r['sha'] not in seen: seen.add(r['sha']); ph.append(r)
ph.sort(key=lambda r: (str(r.get('date') or '9999'), r['name']))
# mark near copies (same scene, almost same picture) against recent neighbours
for i, r in enumerate(ph):
    r['id'] = i + 1; r['near'] = next((q['id'] for q in ph[max(0, i - 12):i] if sum(a != b for a, b in zip(q['dh'], r['dh'])) <= 6), None)
clips = {}
for r in rows:
    if r['kind'] == 'clip': clips.setdefault(r['name'].rsplit('.', 1)[0].lower(), r['path'])
for r in ph: r['clip'] = clips.get(r['name'].rsplit('.', 1)[0].lower())
json.dump(ph, open(O + '/photos.json', 'w', encoding='utf8'), ensure_ascii=False, indent=0)
C, R, W, H = 8, 5, 236, 262; F = ImageFont.truetype(str(__import__('pathlib').Path(__file__).parent.parent / 'fonts' / 'Anton-Regular.ttf'), 18)
for s in range(0, len(ph), C * R):
    im = Image.new('RGB', (C * W, R * H), '#222'); d = ImageDraw.Draw(im)
    for k, r in enumerate(ph[s:s + C * R]):
        t = Image.open(f"{O}/thumbs/{r['thumb']}"); t.thumbnail((W - 6, H - 26)); x, y = k % C * W, k // C * H
        im.paste(t, (x + (W - t.width) // 2, y + 23)); d.text((x + 4, y + 1), f"{r['id']}  {str(r.get('date') or '?')[2:7].replace(':', '/')}" + ('  ~%d' % r['near'] if r['near'] else ''), font=F, fill='#ffd84a')
    im.save(f'{O}/sheets/s{s // (C * R) + 1:02d}.jpg', quality=86)
print(len(ph), 'unique photos,', sum(bool(r['near']) for r in ph), 'near copies,', sum(bool(r['clip']) for r in ph), 'with a live clip')
