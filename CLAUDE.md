# montage_claude — how to cut shorts for the owner

The owner records Russian-language talking-head videos (topic: AI, social networks, content),
sends a Google Drive link, and expects finished vertical shorts + titles + covers.
Talk to the owner in Russian, casually, short messages.

## ALWAYS ask before cutting (every new video)
After `prep.py` (so you can already propose concrete moments), and BEFORE rendering anything, ask the owner
these six questions — use AskUserQuestion (max 4 per call → two calls), give concrete options with your
recommendation first, based on the transcript:
1. **Длина** — how many seconds per short (e.g. 30 / 45 / 60 / as the thought needs) and how many shorts.
2. **Ретушь** — where: `nose_tip`, `nose`, `forehead`, `cheek_left`, `cheek_right`, `between_brows` (scripts/skin.py
   ZONES) + general skin smoothing strength (0 = off, 0.5 = light default). Offer a 9:16 before/after screenshot.
3. **Графики** — insert charts? Propose the exact numbers/claims from the speech for each card (never invent data,
   show the source the owner named).
4. **Картинки** — insert images? Which ones (owner sends them or names them; nothing downloaded from random sites).
5. **Бесконечное видео** — make it loop endlessly? If yes, pick an ending that flows into the opening
   (e.g. the last phrase leads into the first sentence) and set `"loop": true`.
6. **Переходы** — transition effects or plain cuts? (He dislikes glitch and shake; offer whip / zoom / flash / none.)
Then render with the answers. If he already answered some of these in his message, don't ask them again.

## THE STANDARD (owner, Nov 20 2026: «95% всё хорошо, без ошибок, склейка очень хорошая — делай так всегда»)
The 12-video outdoor batch (projects v7_*) is the reference. What made it good — always do this:
1. Transcribe with VAD + no conditioning (scripts/transcribe.py) so every retake is a separate line.
2. Read the whole transcript; for each video keep ONE complete thought. Short clips (15–35 s) that are
   complete are shorts too — never skip a video because it is short; ask if unsure.
3. Keep only the LAST complete take of every phrase; drop abandoned starts and «продолжение следует».
4. Prefer few large parts in the original order; cut only whole phrases. Let make_short cut the pauses.
5. Before rendering, print and READ the final caption text of every short end to end: no repeats, no
   cut words, no missing words, the meaning flows from hook to conclusion.
6. Render with: fps 60, crf 17, punch-in 1.12 + drift 0.06, no transitions, light-red terms, quiet music,
   retouch {skin 0, tone 0.2, nose_red, spots}. Native vertical sources are used as is (no upscaling).
7. **Every video starts smoothly, without abrupt cuts** (Dec 3 2026: a cut inside the first sentence at ~3.5 s read as «перебивка» → set `smooth_start` to cover the WHOLE first sentence, e.g. 5.0): the first ~3 s have no jump cuts and no punch-in
   (`smooth_start`, default 3.0 s — small pauses in the opening stay in).
8. CHECK THE SOURCE FIRST, before any work: native phone files (.MOV/HEVC, vertical, real 60 fps) give the
   good result. The Nov-20 indoor batch (v6_*) came as re-encoded 1920×1080 H.264 «60 fps» with every frame
   doubled and an IRREGULAR duplicate pattern — the judder was baked into the source; no render setting fixed
   it (the owner confirmed: «проблема была в исходниках»). Count duplicate frames over ~120 source frames;
   if there are many / the pattern is irregular, TELL THE OWNER and ask for the original phone files
   (upload the .MOV to Drive as is, no editor/converter) instead of cutting it.
9. Run ONE render queue at a time (two runners once wrote the same file and corrupted it); after
   rendering, decode-check every file before sending (`ffmpeg -v error -i f -f null -`).

## Setup in a fresh session
1. `bash setup.sh` (pip deps, Inter fonts, ~1.6 GB whisper model into `./models`). In the `montage_claude`
   cloud environment this runs automatically at session start.
2. Network hosts needed (already allowed in the `montage_claude` and Default environments):
   `huggingface.co`, `cdn-lfs.hf.co`, `us.aws.cdn.hf.co`, `cas-bridge.xethub.hf.co`, `cas-server.xethub.hf.co`,
   `drive.google.com`, `drive.usercontent.google.com`.
3. The Google Drive connector can't list/write files (missing permission) → download by link
   (`drive.usercontent.google.com/download?id=…&export=download&confirm=t`); the owner must share
   "anyone with the link". A Drive *folder* link: fetch the folder page with curl and parse file ids from `_DRIVE_ivd`.

## Pipeline
```
python3 scripts/prep.py <drive link> projects/<name>      # download, transcript, pauses, faces, config.json
# read projects/<name>/transcript.txt, choose shorts, fill "shorts" in config.json
python3 scripts/make_short.py projects/<name>/config.json <short_id>   # renders out/<short_id>.mp4
python3 scripts/pick_frames.py src.mp4 config.json <short_id> sheet.jpg 8   # best cover frames
python3 scripts/cover.py covers.json                        # covers
```
A short is `{"id", "parts": [[a,b], ...], "start", "end", "hook"}` (start/end = first/last part bounds;
`hook` = title shown in the first 3 s, `\\N` = line break). `parts` lets you stitch pieces and drop repeats.
Per-short `"fixes"` map recognised words to the right spelling. Source is assumed 1920×1080 landscape.
Render one short at a time (≈1–1.5 min each); the frame pipeline keeps memory low.

## Effects (scripts/fx.py) — full option list in `examples/short_example.json`
Per short in config.json (anchor by `"word"`, source time `"at"` or output time `"out"`):
- `emphasis` — big pop-up text with pop sound: numbers, key claims («53%»). `"shake": true` exists but the
  owner finds shake often inappropriate — don't use it unless asked.
- `inserts` — image card (white rounded frame, shadow, slight tilt) with pop-in + pop sound. The owner LIKES
  charts: when the speech has numbers/stats, add a generated infographic with `"card": {...}` instead of `"img"`
  (kinds `bars`, `stat`, `versus`, `columns` — see `scripts/card.py`). `pos: "auto"`
  fits it above the head (may cover hair, never the eyes) or between chin and captions.
  Images go to `assets/images` (or any path). Never invent facts on a card; label sources honestly.
- `transitions` — `flash` | `whip` | `zoom` | `glitch` | `shake`, each with a matching sound.
  The owner does NOT like `glitch` and finds `shake` usually out of place — prefer `whip`, `zoom`, `flash`.
  Auto: a `whip`+whoosh only where the short jumps > 30 s of source (`fx.part_gap`); trimmed repeats stay plain cuts.
- `clips` — someone else's video inside the short: `{"file": path, "from": 20, "to": 35, "word"/"at"/"out": anchor,
  "layout": "full" | "split" | "card", "audio": "mute" | "mix", "audio_db": -8, "label": "Simons & Chabris, 1999"}`.
  `full` = clip over a blurred copy of itself, `split` = clip on top / speaker below (best when he comments on it),
  `card` = small framed clip above the head. Always label the source; keep foreign footage short (Content ID).
- `sfx` — extra sounds: whoosh, swipe, pop, click, ding, riser, boom, glitch (`assets/sfx`).
- `music` — `{"file": "auto", "volume_db": -22, "duck": true}`; "auto" takes the owner's own track from
  `assets/music` first, the synthetic `placeholder_lofi_88bpm.wav` only if there is none. Ducked under the voice.
  The owner will write his own music — always prefer his tracks.
- `lut` — `warm` | `cool` | `contrast` | `film` (`assets/luts`, regenerate with `scripts/gen_luts.py`).
- `retouch` — `{"skin": 0.5, "nose_red": true, "warmth": 2.5, "spots": ["nose_wide"], "zones": []}`
  (global or per short; covers take it too). Video uses `skin.Retoucher`: YuNet face + landmarks EVERY frame
  (works on 3/4 and side views — the frontal Haar detector missed them and the pimple showed), smoothed and
  held through short dropouts; the nose area is centred on the nose-tip landmark and pulled to the CHEEK tone
  (+warmth so it's never pale); small red dots removed (`spots`). Extra redness zones (`forehead`,
  `cheek_left`…) via `zones`. The owner checks the nose tip frame by frame — verify with a nose contact
  sheet over the whole short (uniform frames + fastest-motion frames) before sending.
- `head_frac` 0.28 + `zoom` 1.06 + `cap_margin` 360 — DEFAULT for 16:9 → 9:16 reels (owner, Dec 3 2026): head higher than mid-screen («голова в центре — плохо») but NOT a big close-up («я слишком большой, просто голова в камере»); 0.18/1.12 was too tight. Captions on the chest, never on the beard.
- `teeth` (inside `retouch`, e.g. 0.6) — light natural teeth whitening (owner, Dec 2026); `zoom_anchor: "top"` —
  punch-in/drift crop only bottom/sides so the headroom above the head stays (16:9 → 9:16 reels).
- `phone_fx` — when he holds up the phone: screen lights up with a text («HELP»), room dims, light spills on the
  hand/face. Track first: `scripts/phone_track.py src out.json --seed-t T --seed "TLx,TLy TRx,TRy BRx,BRy BLx,BLy"
  --from A --to B` (optical flow; seed corners read off a gridded full-res frame), check the quads on a sheet,
  then `"phone_fx": {"track", "on", "off", "text", "dim", "glow"}` per short (covers take it too). Keep the phone
  inside the 9:16 crop (`x_shift`).
- `loop` — `true`: endless video. Last segment uses the first segment's zoom, HARD cut back to the start (the
  owner disliked the dissolve; `"loop_xfade": 0.35` re-enables it), music has no audible fade, hook title hidden (`"hook_in_loop": true` to keep it). The CONTENT
  must loop too: end on a phrase that leads into the opening line (e.g. end «…ролик, который тоже начался
  с вопроса, рассчитанного на то, чтобы тебя зацепить» → start «Ты заметил, что интернет…»).
- `prefilter` — ffmpeg filter chain applied to the source first. Low-light / evening footage (owner liked it):
  `hqdn3d=5:4:8:6,curves=all='0/0 0.08/0.12 0.25/0.36 0.6/0.72 1/1',eq=saturation=1.06,unsharp=5:5:0.45`
  (denoise + lift shadows/mids, blacks stay black — plain gamma made a grey veil). In low light the nose retouch
  does NOT work (owner) — set `"skin": false` (no retouch at all) for evening/night footage.
- Indoor warm-lamp footage, owner liked (Dec 2026) — «красивый цветокор» prefilter:
  `curves=all='0/0.015 0.25/0.23 0.5/0.5 0.75/0.78 1/0.985',colorbalance=rs=-0.04:bs=0.05:rm=-0.02:bm=0.02:rh=0.03:gh=0.01:bh=-0.02,eq=saturation=0.94`
  Owner (Dec 3 2026): face retouch on video «сильно выделяется» — default to NO face retouch (only `teeth` if asked).
- `fx.progress_bar`, `fx.watermark` ("@nick") — off by default.
- `terms` — list of terms (global or per short) coloured light red (`term_color`, default FF6B6B) in the captions;
  word forms match by stem, multi-word terms colour every word. The owner wants terms highlighted.
- `drift` — slow push-in within every segment (e.g. 0.06) = «больше динамики» without transitions.
  Owner's current default (Nov 2026): punch-in zoom on cuts + drift 0.06, NO transitions (`fx.auto: false`).
- `fps` / `crf` / `maxrate` — 60 for 60 fps phone footage; output is BT.709-tagged, capped at 25 Mbps.
End every part at least ~0.25 s after the last word's end time (whisper `e`), never on it — otherwise
the last word gets clipped («подумай» was cut off).
Taste: 1–3 accents per short (one emphasis, one insert/glitch, a ding on the punchline). Don't put a sound
on every cut. All bundled sounds/music/LUTs are synthesised by `gen_sfx.py` / `gen_luts.py` — royalty-free.

## What the owner wants (learned the hard way)
**Choosing shorts**
- Each short = one complete thought: strong hook at the start, a *finished* ending. Never end on a teaser
  ("и вот это проблема номер один", "продолжение следует").
- No repetitions inside a short (same phrase/term said twice → cut one). Use `parts` to stitch.
- Watch for retakes: whisper may skip a repeated take (a word stretched over many seconds = suspicious) —
  re-transcribe that stretch alone and pick the better take. transcribe.py now uses VAD and no previous-text
  conditioning so retakes show up as separate lines (Nov 2026: «Но почему мы снова и снова…» was said twice
  and slipped into a short). Before rendering, READ the final caption text of every short end to end:
  no repeated phrases, no sentence cut mid-way, every part ends on a full phrase, the meaning flows.
- The owner often starts the sentence over when he stumbles: always keep only the LAST complete take,
  drop the abandoned starts.
- Never leave pieces with no speech: make_short drops keep-segments without words (a 1 s silent piece with
  a punch-in looked like a glitch to the owner).
- ≤60 s preferred; up to ~70 s is fine if the thought needs it.
**Edit**
- Pauses cut by audio silence (not whisper timestamps). Punch-in zoom 1.12 toggles on jump cuts.
- Subtitles: white, thin black outline, 1–3 words, lowercase, Inter ExtraBold, lower third.
  Dec 2026: `cap_mode: "word"` (DEFAULT) — word-by-word: each word appears exactly when spoken (60 ms fade-in),
  words not yet said keep their place invisibly so the line never shifts («чтобы прям по слову»). `"group"` = old mode.
- Typewriter accent: emphasis `"anim": "type"` (letters + cursor + click), `"y"` just under the chin (owner: «ниже
  головы»); for native vertical night selfies the chin sits ~1300–1400 px → y ≈ chin, `cap_margin` ≈ 200.
  Prepositions/short conjunctions (в, к, на, с, по, и, а, не…) are NEVER the last word of a caption — they move
  to the next caption with their word; particles (же, ли, бы) stay with the previous word. Lines longer than
  18 chars shrink the font instead of wrapping. (Implemented in make_short.py — keep it that way.)
- Retouch: light skin smoothing (strength 0.5) + redness fix only in the zones he names (default: nose tip),
  matched to the surrounding skin tone (it must never look pale). The owner dislikes heavy/plastic smoothing.
- Loudness −14 LUFS.
- **Remove / lower music in a recording**: `scripts/separate_voice.py in out_dir` — HTDemucs (safetensors weights from
  HF `AEmotionStudio/htdemucs-models` in `models/demucs`; dl.fbaipublicfiles.com is blocked) → `vocals.wav` + `music.wav`.
  Remux with the video stream COPIED (`-c:v copy -tag:v hvc1`), voice mono-centred, −14 LUFS; music at −16 dB if kept.
- **Other people's voices in the background**: `scripts/remove_bg_voices.py vocals.wav out.wav [words.json]` —
  MossFormer2 speaker separation (pip `clearvoice`; it pins numpy 1.26, pipeline still works) used as a mask on the
  full-band stem (−18 dB on the background voices in Dec 2026 test); words.json from whisper silences the gaps.
- **Audio (Dec 2026)**: the voice is ALWAYS mono in the centre — sources often have the voice in ONE channel only
  (v10: left −33 dB, right −91 dB; every short sounded left-only). make_short takes the channel with the voice
  (`pan=mono`) and outputs it on both channels. Check L == R on every render.
- Pauses: `scripts/silences.py` — silencedetect threshold adapts to the recording level (quiet indoor takes: ≈ −45 dB;
  the old fixed −35 dB clipped soft word starts/ends — «обрывки в словах»), plus a word guard in make_short
  (a cut edge never lands inside a word).
**Covers (1080×1920)**
- CURRENT STYLE (Nov 23 2026): `scripts/cover_dyn.py`, layout `behind` + `"front": true` — two giant words on top
  (2nd one red), short white line at the bottom, text IN FRONT of the speaker (not behind the head) but SMALL
  and never over the face (big_size 140, size 95, big_y 420, head_top 600, y 1570),
  `"retouch": "still"` (organic frequency-separation retouch, also in low light). Dec 3 2026: owner wants covers
  NOT dark (`"light": true`) and no face retouch (`"retouch": null`).
- SAFE ZONE: the channel grid crops covers to ~2:3–3:4 (≈240 px top & bottom cut). All text within y 260..1660;
  always check a 3:4 centre-crop preview before sending (owner: top line was cut off).
- Plain natural frame (with the same retouch) + title. NO colour grading, NO purple look, NO cut-out/outline,
  NO emoji. Soft dark fade at the bottom only.
- Title: sentence case, Inter SemiBold ~130 px, white, 2–3 short lines bottom-left (≤13 chars per line so all
  covers have the same big size), the key word on a violet brush stroke.
- Title text must be punchy and understandable WITHOUT watching the video, addressed to the viewer
  (good: «Ты споришь с ботом», «Половина интернета — уже боты», «Все блогеры копируют друг друга»;
  bad: «Неделя работы или 10 копий?» — unclear).
- Frame: sharpest frame, face frontal, eyes INTO the camera, pleasant face (mouth closed or slight smile, no
  mid-word grimace, no teeth). Use `pick_frames.py`, look at the sheet, and if unsure offer 3 numbered options.
**Delivery**
- Send each short with SendUserFile as soon as it's rendered (don't batch); check a few frames first.
- Make the cover for EVERY short right away, without being asked (owner, Dec 7 2026: «делай сразу для каждого превью»). Night footage: pass the short's `prefilter` to cover_dyn so the cover is as light as the video.
- Show visual changes as 9:16 screenshots / before-after.
- For every short give a title (+ one alternative). Offer descriptions/hashtags.
- Remind that the container is temporary — the owner downloads the files.

## LONG VIDEOS (YouTube 16:9) — separate chat, owner Dec 14 2026
Same standards as shorts (last take only, no repeats, silence cuts + word guard, mono voice in the centre,
−14 LUFS, smooth start, one render queue, decode-check, send as soon as ready, remind that the container is temporary).
Differences — ASK the owner at the start of every new long video (AskUserQuestion, recommendation first):
format (16:9 1920×1080 / 4K as shot, or vertical source → 16:9 with blurred sides), how tightly to cut pauses
(long videos: calmer, keep breathing room), subtitles burnt in or not (default: none, offer an .srt for YouTube),
music (very quiet or none), accents (typewriter / charts / inserts — fewer than in shorts), retouch (default none).
Deliverables: the edited video, a YouTube thumbnail 1280×720 (same light cover style, text never over the face,
eyes into the camera), title + alternative, description with chapter timecodes (00:00 …) taken from the
transcript, and suggested shorts moments from the same video. Long renders: render in parts only if needed,
watch memory/disk, never two queues at once.

### Long-video pipeline (16:9) — `scripts/prep_long.py` + `scripts/make_long.py` (Dec 14 2026)
```
python3 scripts/prep_long.py projects/<name> raw/A.MOV raw/B.MOV::night raw/C.MOV::warm   # normalise, join, transcript…
python3 scripts/make_long.py projects/<name>/long.json --dry          # prints the caption text: READ it
python3 scripts/make_long.py projects/<name>/long.json --preview 0:20 # quick look; --audio = sound only
python3 scripts/make_long.py projects/<name>/long.json               # out/<id>.mp4
```
- Several clips are joined in order into one `src.mp4` (1920×1080, 60 fps, per-clip prefilter `::night` / `::warm` / chain);
  `clips.json` = where each clip sits. Then the usual prep (transcript, silences, faces).
- Owner's reference style (Dec 14 2026, documentary essay, cuts every ~3 s): talking head with two framings
  (`zoom` 1.22 toggles on real cuts, wide again at every new clip) + slow `drift`; documentary inserts on black:
  `title` (cold open: text typed over a picture with a cursor), `broll` (picture with slow push-in + source label
  bottom-right), `cards` (a sentence he says, typed word by word in sync with his voice — no captions meanwhile).
  Typewriter look everywhere: JetBrains Mono, black text on white plates; soft clicks on typing (`click_db` −20).
- Captions EVERYWHERE (owner: «везде должны быть субтитры, можно не по центру, крупно, красиво»): word-by-word
  plates growing at the lower left (`cap.size` 58), never across a sentence end, a lone last word pulls its
  neighbour along; `cap.big` phrases = large centred plate (e.g. the punchline «я ничего не делаю»).
- Whisper often stretches a word over a pause («я» 43.63–44.55 with silence 43.70–44.45): make_long moves the word
  edge out of a long pause, so captions are on time and the pause is cut. Start a part AFTER such a ghost word.
- Voice chain (owner asked for compression): high-pass 80 Hz, afftdn 8, compressor 3:1 (−24 dB), de-esser,
  final loudnorm on the whole mix (clicks/music included) → −14 LUFS, L == R.
- B-roll = PUBLIC DOMAIN only (owner chose it): Wikimedia Commons + NASA (hosts allowed in the environment). The
  Commons API rate-limits hard (429): fetch metadata once, download STANDARD thumbnails
  (`upload.wikimedia.org/wikipedia/commons/thumb/<h0>/<h0h1>/<Name>/1920px-<Name>`, h = md5 of the name with
  underscores; 1280px if 1920 is throttled) with pauses; `thumb.wikimedia.org` and odd widths are blocked/limited.
  Check the licence on the file page, label every picture (artist, «title», year), list the links for the description.
- Deliverables also: `out/thumbnail.jpg` 1280×720 (face on the left, plates on the right, never over the face).
- **Owner feedback on long1 (Dec 14 2026) — CURRENT long style**: typewriter plates over the video looked bad
  («на чёрном фоне хорошо, в самом видосе нет»), NO picture inserts. Captions ONLY in key places (`cap.mode: "none"`
  + `kinetic`, ~1 per 40–60 s): words fly in when spoken, one HUGE word + small ones (Inter Black/ExtraBold,
  uppercase, red `accent` on a punchline), placed BEHIND him (MODNet matte, `models/modnet`, also pastes the chair
  over the text) left/right; `maxw`/`y` are measured from the matte so a big word never hides behind him/the chair
  (`side: "auto"` picks the side with room). Rare info `panels` like his reference (dark frosted glass, red-dot label,
  big title, numbered rows with red pills, red footer + progress line), e.g. «это не лень» growing by one reason each time.
- Kinetic glitch (owner, Dec 15 2026: half-transparent «П» of «ПРИВЫК» behind the chair): the matte edge is HARD
  now and the free room is measured over the whole phrase (start/mid/end, union of mattes + drift margin).
  Before a full render, preview every kinetic window and look at 3 frames of each.
- Shorts from a long video with clips from different shoots: `"per_part_crop": true` re-centres the 9:16 crop per
  piece (night selfie face is bigger and elsewhere). make_short now corrects the final mix to exactly −14 LUFS
  (one-pass loudnorm gave −12.4 on a 22 s short).
- long3 (Dec 15 2026, Jonestown documentary, his own rough cut with archival footage): MORE kinetic text (~1 per
  20–25 s on his talking parts), clean bottom `subs` ONLY on on-location/archival footage (`subs.ranges`), and a
  `labels` plate bottom-right «ВИДЕО С МЕСТА СОБЫТИЙ» + place · month/year (never on his own walking selfies; never
  invent dates — ask him). `level` {target −18}: every sentence levelled before the compressor («звук везде должен
  звучать одинаково»: selfies −14 vs studio −19…−25 → all −13.3…−14.9). `theme: "noir"` (grey tones, serif big words,
  light accent, film grain on text) — owner asked for it. His own pacing on archival parts stays (`keep_pauses`).
- His own edit already composed (insets, maps): `zoom` 1.0 + `drift` 0 — the punch-in cut his inset photo at the
  frame edge («картинка криво стоит»). Sensitive picture: `blur_boxes` [{from, to (source), box [x,y,w,h], sigma 5,
  icon "ban"}] = light blur + red «prohibited» sign; find the box/frames by frame differencing, kinetic text placed
  under it with explicit side/margin/maxw/y.
- long3 feedback (Dec 15 2026): «субтитры лагают, вставки текста лагают» → NO subtitles on archival; instead `typer`
  {text: cleaned sentences [[src_a, src_b, "грамматически чистый текст"]], ranges} = small mono text typed in the
  middle on a fixed dark plate, in sync with the voice, gone before the archival range ends. Write the text yourself
  from the audio: no stutters/repeats, proper punctuation. Matte has NO temporal blending (it trailed the head).
  «блоки должны исчезнуть до того как картинка поменяется»: `scene_cuts` (work/cuts.txt from scene detection 0.25)
  → every kinetic/panel block ends (exit animation included) before the next scene change; a panel starting right
  before a cut moves into the new scene. No kinetic/panels on archival parts.
- Shorts with archival / on-location footage (owner, Dec 15 2026: «чтобы было видно хорошо что происходит, можно
  обрезать и показать больше»): `fit_ranges` (source) in make_short → the whole 4:3 centre of the frame at the reel's
  full width over a dark blurred copy (captions sit on the blur below); his talking parts keep the face crop.
  `blur_boxes` work in shorts too. Music: the owner's track via `music.file` (Myuu «Metamorphosis», −24 dB, ducked).
- `keep_pauses` [[a, b]] — his own comic timing (the cat insert) is not pause-cut.
- Dirty / dusty desk on a tripod shot: `scripts/cleanplate.py build src work/clean --ranges … --poly …` (median plate,
  specks removed) + `"cleanplate": {"dir", "ranges"}` — only where the desk is visible, hands untouched.
- Speed: ~3× realtime per output second + ~3 min audio for 8 min; `--keep-audio` reuses the sound for previews.
- DELIVERY of long videos: SendUserFile refuses > ~400 MB and the app can't download big files («файл слишком
  большой»). Split the full-quality render losslessly into parts ≤ ~170 MB (`ffmpeg -i f -c copy -map 0 -f segment
  -segment_times … -reset_timestamps 1`), decode-check each, send part 1 first to confirm the download works; also
  offer one file ≈ 180 MB (2-pass x264 ~2.9 Mbps, 1080p60).

## Assets
`assets/sfx`, `assets/music`, `assets/luts`, `assets/overlays`, `assets/images` — owner's effect packs
(whooshes, pops, music beds, .cube LUTs for `ffmpeg lut3d`, overlays with alpha, memes/logos). Use them when present.
Heavy packs may live in a shared Drive folder instead — ask for the link.
