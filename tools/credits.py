"""Writes CREDITS.md for the museum pieces that the film really uses, and lists the files nobody uses.
python tools/credits.py <record.json> ...   each record is a list of {name, title, creator, date, source, url, licence}"""
import sys, re, json, pathlib
here = pathlib.Path(__file__).parent.parent; code = (here / 'story.py').read_text(encoding='utf8'); names = set(re.findall(r"'([\w-]+)'", code)); rec = {}
for f in sys.argv[1:]:
    for r in json.load(open(f, encoding='utf8')): rec.setdefault(r['name'], r)
used, idle, lost, rows = [], [], [], []
for f in sorted((here / 'art').rglob('*.*')):
    if f.suffix == '.json': continue
    (used if f.stem in names else idle).append(f)
one = lambda s: re.sub(r'\s+', ' ', str(s)).replace('|', '/').strip()
for f in used:
    r = rec.get(f.stem)
    if not r: lost.append(f.stem); continue
    rows.append(f"| `{f.relative_to(here).as_posix()}` | {one(r['title'])} | {one(r['creator'])} | {one(r['date'])} | [{one(r['source'])}]({r['url']}) | {one(r['licence'])} |")
(here / 'CREDITS.md').write_text("# Credits\n\nEvery old paper, stamp, postcard, flower and print in the film comes from a museum, a library, an archive or Wikimedia Commons, and is marked public domain or CC0 there. The licence in each row is what the linked page or its data said on 2027-01-01.\n\n| File | Title | Made by | Date | Source | Licence |\n|---|---|---|---|---|---|\n" + '\n'.join(rows) + "\n\n## Fonts\n\nAll fonts in `fonts/` are from Google Fonts, under the SIL Open Font License or the Apache License 2.0. The licence texts are in `fonts/licences/`.\n\n## Photos, words and music\n\nThe photos and the words belong to the person who made this film. The song belongs to its own rights holders and is not covered by any licence here.\n", encoding='utf8')
print('used', len(used), 'rows', len(rows), 'without a record', lost); print('not used', len(idle), ' '.join(f.stem for f in idle))
