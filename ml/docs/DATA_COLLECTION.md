# Data collection flights

Public datasets teach the model what people look like from the air. **Only
our own flights teach it what *our* people look like, on *our* camera, at
*our* height, and only our own flights can test it.** Every final number
comes from a flight the model has never seen.

## What to fly

| | Scout set (`own_40m`) | Confirm set (`own_15m`) |
| --- | --- | --- |
| Height above ground | 40 m (also some at 35 and 45 m) | 15 m (also 10–20 m during descents) |
| Camera | Camera Module 3, 2304×1296, 1 ms shutter, focus fixed at infinity, exactly as `configs/deploy.yaml` | same |
| View | Straight down. Include some frames in turns (banked) | Straight down, hovering |
| Speed | Survey speed (15–20 m/s) and slow passes | Hover and slow descent |
| How | Run the perception service in shadow mode, or `rpicam-still` at 2–3 fps | same |

**Minimum before the first real training round:** 6 sessions over at
least 3 different sites, about 300 frames with people at each height. After
that, every test flight adds data: the service saves every 10th frame and
every frame with a detection to `captures/`.

## Scenes

The brief describes a flash flood in a semi-urban settlement near a river.
Get as close to that as you can:

- Water edges, shallow water, mud, wet grass, flood debris, rooftops and
  terraces, roads, open fields, tree shade.
- **Empty scenes too.** Background frames with no one in them teach the
  model what *not* to report.
- **Decoys**: tarps, clothes on the ground, logs, bags, buckets, a bicycle,
  a dog if one is around. These are the false alarms that cost a quad trip.
- Sun high and low, cloudy, glare on water. Daylight only (brief §7).

## People and mannequins

The brief says survivors may be "real humans or dummies" (§1), with no
ratio given, so collect both.

- **Volunteers**, with written consent from each person: lying face up,
  face down, curled, sitting, kneeling, standing, waving, half in water if
  safe, partly under a tree or a sheet.
- **Mannequins / dummies**: in every pose a mannequin can take, in bright
  and dark clothing, some in rescue-orange, some in drab colours.
- Groups: two or three people close together (the model must keep them
  apart).
- Mixed clothing: bright, dark, patterned, wet.

Keep volunteers briefed and away from the take-off and landing area. Follow
the venue's safety rules and get permission to fly over the site.

## Folder layout and naming

```
data/raw/own_40m/images/<site>_<session>/<frame>.jpg
data/raw/own_40m/labels/<site>_<session>/<frame>.txt    # after annotation
data/raw/own_15m/images/<site>_<session>/...
```

`<site>_<session>` is one split group, for example `riverbank_s1` or
`campus_s2`. A whole group goes to train, val or test, never split. Write
one line per session in `data/raw/sessions.csv`: date, site, height, time,
weather, sun, people and mannequins present, and the pilot.

## Choosing the test flight

Before training anything, pick one or two complete sessions from a site
that's also represented elsewhere, and put their group names in
`configs/datasets.yaml → split.test_groups`. Don't look at the model's
output on them until the final evaluation. Pick one more session for
`val_groups`.
