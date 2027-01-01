# Love is Violent

[![The title page: cut-out letters, a poppy and a stamp on pink paper](title.jpg)](https://ahmadmundoc18-cpu.github.io/love-is-violent/)

A film of 3 minutes and 18 seconds, made of torn paper in pink and blue. A piece of prose is pasted together from ripped clippings and cut-out letters, next to stacks of about 490 photos and six short video clips, with old stamps, playing cards, flowers and prints in between. Every picture lands on the beat or the half beat of the song. Nothing slides, drops or tears: one moment it is not there, the next moment it is.

**[Watch it here](https://ahmadmundoc18-cpu.github.io/love-is-violent/)**, with sound. The sharpest copy (1920 × 1080) is attached to the [latest release](../../releases/latest).

## The look

Each page has one clear picture and a lot of calm paper around it. New photos land on top of the last one, like a stack. The colours borrow from the record covers of the band TV Girl: hot pink, sky blue and cobalt on near black, photos printed in a single colour, and the same figure repeated in different inks. No artwork of theirs is used.

## How it is made

There is no video editor and no template. Three Python files build every page as a collage, in layers, with torn edges, paper fibres and shadows, and then film it.

| File | What it does |
|---|---|
| `story.py` | The film, page by page: the words, which photos, which old papers, and the beat each piece appears on |
| `film.py` | Lays out the pages, keeps the words inside the picture, moves the camera, adds the light and the grain, renders |
| `paper.py` | The paper itself: tearing, scissor cuts, stamps, photo prints in one or two inks, cut-out letters |
| `tools/` | One-off helpers: read the photos, find faces, cut people out, find the beats, cut stamps out of scans, check the words, write the credits |

The old papers are real scans from museums, libraries and Wikimedia Commons, marked public domain or CC0. [CREDITS.md](CREDITS.md) lists every one. The fonts are free too; their licences are in `fonts/licences/`.

## Render it again

**Without the photos nothing here runs, not even the word check.** The photos, the song and the plain text file are not in this repository.

It needs Python 3.12, the packages in `requirements.txt`, and `ffmpeg` with `ffprobe`.

1. Make a folder named `private`, copy `where.example.json` into it as `where.json`, and fill in your own folders.
2. In the work folder, make the folders `thumbs`, `sheets`, `pics`, `cut` and `models`. Three models go into `models`: `face.onnx` is [YuNet from the OpenCV zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), `human.onnx` and `isnet.onnx` are `u2net_human_seg` and `isnet-general-use` from [rembg](https://github.com/danielgatis/rembg/releases/tag/v0.0.0).
3. Run the helpers in this order:

```
python tools/index.py <originals> <work>            reads the photos and their dates
python tools/sheets.py <work>                       contact sheets, to choose from
python tools/prep.py <work>                         resizes the photos and finds the faces
python tools/cut.py <work> human 0 1 <numbers>      cuts people out of the photos with these numbers
ffmpeg -i song.mp3 <work>/song.wav
python tools/beats.py <work>                        finds the beats
```

Then the film itself:

```
python film.py board                            every finished page on one sheet (DRAFT=.75 makes it quick)
python film.py still 7 5                        page 7, five seconds in (pages count from 0)
python film.py render "Love is Violent.mp4"     the whole film
python tools/words.py private/prose.txt         checks the film against the text, word for word
```

Faces and cut-outs were found with models that run on the computer itself. The film was made with [Claude Code](https://claude.com/claude-code), which also looked at test pages.

## Rights

- The photos and the words are private work. Please do not copy or repost them.
- Names on badges, cards and letters in the photos are blurred on purpose.
- The song belongs to whoever recorded it.
- The code is here to read. It has no licence for reuse.
