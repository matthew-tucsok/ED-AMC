# How ED-AMC works

"The mapper" below is the part of it that turns pictures into a map.

Input: the picture on screen and the game's journal files. Output: asteroid positions that stay valid between visits, sent to the shared map and drawn over the game.

```
 screen ──► overlay process ── every frame ──► attitude from a few stars ──► draw markers (60/s)
                 │  hands over one frame whenever the mapper is free (about 7-10/s)
                 ▼
            mapping process ─► rocks (GPU network) ┐
                               stars               ├─► live ship position (filter) ─► overlay
                               beacon, panel,      │            ▲
                               compass, speed      ┘            │ every ~0.4 s, worked out in the background
                               surface corners ─► photogrammetry: ship path + points ─► rock map ─► map server
 journal ─► system, ring, prospector results, refined ore ───────────► which rock? ─────┘
```

## Why positions can be stored at all

Four things can be relied on:

* **Stars** are fixed, so they give the ship's attitude without drift.
* **The site's beacon** has a fixed place among the rocks, and the game prints its distance. It is the origin and gives the scale in metres.
* **The rocks** spin (about one degree a second) but keep their places relative to the beacon. All of them circle the planet together, which looks like a slow rotation
  against the stars. They are in the same places again after a supercruise hop and after two hours with a logout in between (see "The shared map").
* **Contents** stay with a rock. In 983 real prospector results, rocks prospected again on later visits, up to six days apart, showed the same percentages to the last digit,
  and no two rings ever shared a set. Exact percentages are a fingerprint.

## Frames of reference

| Frame | At rest in it | Used for |
|---|---|---|
| camera | the ship | pixels; field of view from the game's settings, canonical size 2048x1152 |
| star | the stars | attitude; stored per star system, so later visits use the same one |
| ring | rocks and beacon | this visit's map; the star frame turned along with the ring's orbit |
| site | rocks and beacon | the shared map, on the server |

Ring and site frame differ by a rotation about the ring's axis, because the ring kept orbiting between the visits.

## Steps

**0. Pictures (`app/capture.py`, `app/window.py`).** Windows hands out the pictures of the game's window alone (Windows.Graphics.Capture). Whatever lies over the game,
the overlay included, is not in them, and they go on while another program is in front. So the overlay may stay visible to Discord or OBS. Copying one takes about 2 ms.
Where Windows refuses (noted in `sessions.log`), that part of the screen is copied instead, only while the game is in front with nothing over it, and the overlay is then hidden from all screen capture.

**1. Rocks (`rocks.py`, `segnet.py`).** A small U-Net (2.1 million weights) marks for each pixel whether it is rock and how deep inside its own rock it lies.
Flooding from the deepest points separates rocks that touch or overlap. `measure` then gives centre, size and how trustworthy the outline is.
It runs through ONNX Runtime and DirectML on any DirectX 12 GPU, or on the CPU. If the model file is missing, a classical splitter takes over.

The cockpit's cross bar cuts big, close rocks in two. `bridge` puts the pieces together when only the bar lies between them, no space shows behind it, and the whole is round.
Where the bar is gets learnt during the flight: a narrow band that is dark and never rock. About half of all pictures contain such a rock. Points on the bar itself are not used,
because the bar moves with the ship.

The network learned from SAM2, a large general segmentation model that is far too slow for live use. SAM2 labelled 374 frames offline; the small network learned to imitate it (`training/`).

**2. Attitude (`stars.py`).** Stars are matched against a catalogue that grows during the flight. `quick` checks only a few known stars in 2-4 ms, so the
overlay gets a fresh attitude for every frame and markers stay on their rocks while turning. If too few stars are visible, tracked rocks hold the attitude.
When the expected attitude does not fit, up to 250 rotations from pairs of stars are tried. Each star is compared only with catalogue stars near its expected place,
and the catalogue is thinned above 1,500 entries. Before this, one search could take 0.8 s and the mapper fell to a frame every 2 s in fast flight.

`motion.py` reads stick and throttle and learns in flight how they turn the ship. After a moment without stars it tells the star tracker where to look. On a real
flight, the attitude after a 1 s gap in a turn came within the search range in 97 % of cases with it, 32 % without. If the stars are lost for more than 5 s and none in view is known,
the flight so far is sent and a new piece begins, to be joined by the server.

*On time on the screen (`app/tracker.py` `Heading`, `app/overlay.py` `Beat`).* The mapper gives 6 to 10 results a second, the overlay paints 60 times. Three things keep the marks on the rocks in between.
(1) Painting starts when Windows has just shown a picture, and is meant for the moment the painted picture will be seen: one picture plus 5 ms later. Before, a timer painted for the moment of
painting: the marks trailed the game by 18 ms on average, wandering between 10 and 25 (measured on the screen); now 0, between -3 and +2.
(2) The attitude is carried ahead to that moment. The stick tells how the ship is about to turn, because the ship answers 0.15 s after the hand; the mapper has learnt how this ship answers.
(3) What the stick does not explain is measured from picture to picture and smoothed over 0.06 s. On two flights, turning at 12-30 degrees per second, the marks were off by 1.4 px (half) and 3.7 px (nine in ten)
instead of 5.3 and 9.2, and shook less than half as much (prediction and timing, not the position of the rocks). The place goes on with the ship's speed. Throttle and thrusters were tried for
foretelling a change of speed and did not help. `overlay.log` gets a line a minute with rates and how far off the drawn attitude was.

*Drawn by the graphics card (`app/overlay.py` `Glass`).* The overlay is an OpenGL window; where OpenGL does not work it changes to one drawn by the processor (`Sheet`) by itself, and `draw_on` in the settings chooses.
What is known of the rocks is worked out once per result of the mapper and the cards are painted once and kept (`app/draw.py` `judged`, `_card`). With 900 rocks and 14 cards at 2560x1440 on a Ryzen 5800X and RTX 3060 Ti,
beside the running game: 59 pictures a second of 9 ms, 0.75 processor cores and 7-8 % of the graphics card, against 25 of 34 ms and 0.83 cores before; the processor's window now makes 44 of 17 ms.
Beside a stand-in for the game, about 40 % of the pictures of the processor's window reached the screen one picture late, and 0.4-2.6 % of the graphics card's; the time they are painted for is right for both within 1 ms.

*Holding the attitude.* When a rock fills the view, as in mining, there are no stars. The attitude then goes on from the last one by the controls and is corrected
by the direction to the beacon (marker, else compass). The axes and dead zones come from the game's own `.binds` file, and what was learnt about a ship is kept in a file per ship.
Known rocks stay on screen, nothing new is mapped, and the overlay says "holding attitude". It ends when the error may exceed 9 degrees. If the beacon contradicts the held attitude for 0.7 s, the hold was wrong and
is given up. A weak star match is refused when the beacon's direction contradicts it, unless most stars in view fit.
Meanwhile a search over the whole known sky runs beside the video (`stars.overlap`, 0.05-0.5 s): star pairs give candidate rotations, a flat table of the sky rejects wrong ones after a few misses.

*New sky.* Where no star is known, a second tracker follows the stars in a frame of its own, which also carries the held attitude. All the stars it has collected are laid over the known ones by the same search; that joins the
two exactly. A single picture shares too few stars for this, two maps share many.

*Looking away.* A look at a side panel turns the camera, not the ship, and hides stars, gauge and compass. The heading then follows the controls alone ("looking away - heading kept"). If the gauge showed
a standstill and throttle and thrusters have not been touched since (only the axes bound in the game count; an unused slider may flutter), position and heading are locked for as long as the look takes
("parked"). The same place is kept if the gauge could not be read but the beacon is as far away as before the look. Replayed on the flight of 23 December: every look from a standstill stayed locked, the longest 36 s. The tight hold is for standstill only; used in flight as well it kept wrong headings alive.

*A poor start.* If fewer than 15 stars were learnt before the ship turned to new sky, there is nothing to join, and the second tracker's stars become the map of the sky.

*Standing still.* While the speed gauge shows next to nothing, the position stays, and only the beacon may correct it. Otherwise a mined rock that fills the view and turns looks like a ship flying past it.

**3. Beacon and range (`hud.py`).** The marker on screen gives direction and distance. When it is out of view, the target panel at the lower left still shows the
distance. If another target is selected, both are ignored;
`Status.json` says what is targeted. Distances in Ls or Mm are rejected. The ship's speed beside the scanner is read too: it corrects the length of the velocity, not its direction.
Cut-off digits (1 for 118) are recognised by the readings before and ignored. While the beacon is in view and contradicts the calculated path, the ship stays where the beacon says; if that lasts, the path and what was
mapped along it lately move over. Recognising the position from a pattern of rocks is refused more than 5 standard errors from where the ship can be.

*Distances that go on from one another* (`Engine._follow_run`). Some readings are wrong, and several in a row can show the same wrong number. The ship can only fly so fast, so true readings form a chain in which each goes on from the last.
Readings off the chain are ignored, unless they form one of their own that lasts longer. A chain that has agreed with the position for 1.5 s is trusted: it corrects distance and speed at once, also after a late result of the path calculation.
A new chain that contradicts the position by hundreds of metres must last 1 s (marker) or 3 s (panel) before the ship moves there. The panel's 3 and 8 look alike; if a reading fits only with the two exchanged, it is exchanged.

**4. Compass (`compass.py`).** The small orange compass beside the scanner points at the beacon whichever way the ship faces, to about 1 degree. With the distance from the
target panel that gives a position while the beacon is out of view.

**5. Photogrammetry (`points.py`, `sfm.py`).** About 900 corners in the rocks' surface texture are followed from picture to picture. Every 0.25-0.4 s a key frame is kept, and over
the last nine of them a bundle adjustment works out the ship's path and the place of every corner together. The stars give the camera's rotation, so only positions are unknown.
Beacon marker, compass, distance, speed gauge, known rocks and the distance to a landed limpet all pull on the same solution. It takes about 0.1 s in a background thread.
Between two results a filter (`engine.py`, `_pose`) carries the position on for the overlay.
* Points that stay on their pixel while the stars turn belong to the cockpit and are dropped; they would fake a sideways flight.
* If the beacon shows that the ship is somewhere else than thought, ship, points and recently mapped rocks are moved together. How much of the error a rock mapped earlier
  gets depends on how unsure the ship's place was at that time (`Sfm.share`).
* After a stretch without any sight of rocks or stars, rocks are not matched by place until the beacon has fixed the position again: they look alike.

**6. The rock map (`chart.py`).** Each key frame: which known rocks should be in view, are they there, and what does the picture say about them?
* *Direction:* every outline gives a line on which the rock's centre lies. Lines from different places cross at the centre, whatever the rock's spin. A silhouette is lumpy, so many
  looks from one place count as one.
* *Distance at first sight:* from the surface corners. The rock's own spin fakes part of it, always the same way, so such readings are not averaged; the best one stands.
* *Trust:* a rock gains trust when it shows up where it should and loses it when open sky is there instead. Without trust it is dropped, or marked gone if it was stored.
* *Stored rocks* stay near the place an earlier visit gave them. An outline far from there belongs to a neighbour.
* *Pieces:* two rocks cannot be in the same place, so entries that overlap are joined, if their errors are small enough to tell. Rocks under 45 m are not stored: most are fragments of others.

* *What is forgotten:* fragments, limpets and rocks whose distance never became clear are dropped 15-45 s after they were last seen, unless they were prospected, mined or stored. An hour of mining would otherwise
  leave thousands of them, which slow the mapper down and get mixed up with real rocks. Rocks of more than 600 m radius count as such too: the biggest one that two flights have measured has 547 m.
* *The turning of the ring (`turning.py`).* The field turns against the stars by about a degree a minute, so without a correction marks slip off their rocks. The journal gives the speed of the turning, not its axis. At a
  known site the server tells it. At a new one it is measured whenever the ship stands still, from the common drift of all rocks in view, and the map is then turned to match.

**7. The shared map (`link.py`, `Engine.snapshot`, `Engine.align_absorb`).** Every few seconds the state of the flight goes to the map server: rocks, contents, minings, the outlines of up to 60 moments and some stars
([PROTOCOL.md](PROTOCOL.md)). The server recognises the place from them, works out how this flight's frame lies in the site's, and answers with that rotation, the ring's spin and the rocks known there.
The mapper turns them into its own frame and treats them as rocks to look for: seen where they should be they gain trust, and open sky in their place counts against them.
What came from the server is never sent back as an own finding. When the server takes a recognition back, its rocks go and the flight's own stay.
This runs beside the video; when the server is slow or away for a while, only the shared rocks are missing. The overlay itself appears only once the server has let the program in (`Desk.open`).

**8. Contents and mining (`mining.py`).** The journal does not say which rock an event belongs to.
* *Clocks:* the game's clock can differ from the computer's by 10-20 s, longer than a limpet flies. The difference is measured from `Status.json`.
* *Prospector:* the game targets the limpet. Its marker and distance, once it has stopped moving, give a point on the rock: that names the rock and fixes its distance, however sure the map was (while the ship hovers, a rock's spin can fake its distance), and
  for a while holds the ship's position when the beacon marker is gone. If no limpet marker was seen: the rock the nose pointed at when the limpet left. If that rock is not mapped, a rough stand-in is stored and replaced when a real rock turns up there.
* *Ore:* the prospected rock containing that mineral near which the ship recently worked. If the ship was not near one, nothing is marked.
* *By hand:* Ctrl+Alt+X.
* *Nothing gets lost:* a prospected rock that is not where the map puts it keeps its contents as a rough position until the real rock turns up there.

## Storage

The mapper keeps no map of its own. A flight lives in memory, is written to `outbox` every now and then so that a crash does not lose it, and belongs to the server once it arrived.

A mined rock counts as full again after 3 hours (laser) or 6 days (cracked core); the times are `REFILL` in `engine.py`.

## How well it works

Measured on three recorded flights in one RES (22 December 2026) with the version that kept its map on the PC; seeing and mapping are the same code. Replayed with an outline network that had not seen the flight in question.
Averages over 18 slightly different replays, because single ones differ by luck.

| Check | Result |
|---|---|
| Ship position against the beacon's marker | median 4 m off |
| Rocks large in the picture and nearer than 1.5 km that are on the map | 73 % |
| The same up to 6 km | 88 % |
| Labels that lie on a rock in the picture | 56 % (6 % by chance; the outline check is strict and does not see faint rocks) |
| Distance of a rock when first mapped, against its place found later from other sides | typically 6-10 % off, one in five more than about 20 % |
| Return visit recognised: after 12 minutes, after 2 hours with a logout in between, after a supercruise hop | 12 of 12 (four replays of the three flights in a row), 10-80 s after the start |
| Turn between visits, against the best estimate from all flights | 1-2.5 degrees |
| A rock prospected on two visits ends up as one entry | yes, in all four |
| The same prospected rock in four separately made maps | three rocks 70-180 m apart (median), two rocks about 400 m, 750 m at worst |

Live path (the app's own code, pictures at their real pace) on a Ryzen 5800X and RTX 3060 Ti: 10 pictures a second, 95 ms per picture (95 % under 160 ms),
2.2 processor cores, return visit recognised after 82 s, no errors. Earlier measurements: 150 MB of video memory, overlay 45-58 frames per second.

Tracking on a flight of 4 minutes at a hotspot nobody had mapped before (31 December 2026), replayed with the version flown (4.1.1) and with 4.1.2. The rate is what the mapper reached beside the running game.

| Distance to the beacon, error at 2.4 pictures a second | 4.1.1 | 4.1.2 |
|---|---|---|
| median | 6 m | 1 m |
| nine in ten below | 52 m | 6 m |
| 97 in 100 below | 126 m | 19 m |
| worst | 675 m | 87 m |

The rules were adjusted on this flight. On three stretches of two other flights at a RES the errors were the same or smaller.

Six simulated pairs of visits three hours apart (true positions known): all recognised, stored rocks a median of 25-32 m off, 11 of 12 prospected rocks within 37 m, one a rough guess.

## What has not been shown

* **The current version in the game.** Everything above comes from recordings and simulation. The effect on the game's frame rate has not been measured.
* **Mining.** Nothing was mined in the recorded flights; those rules are tested in simulation only.
* **Other places, ships and settings.** One ring, two cockpits, night vision on, one field of view. The field of view is read from the game's settings, but only 60 has been tried.
* **Hotspots.** A hotspot's marker serves as the fixed point like a RES beacon. This has been used in one ring so far.
* **Flying without night vision.** Rocks are found by the green tint it gives them. Without it the mapper warns on the overlay and maps nothing.
* **Two real players at one place.** The server has only seen simulated ones, and one real flight against an older map of the same player.

Known weak spots: claimed errors are too small for about one rock in five. Flying straight at a rock gives little to measure distance by, until a limpet lands on it.
A rock may lose its place in the picture when the ship turns fast and pictures are dropped. The ship's direction from the beacon is less certain than its distance: after minutes without the marker in view it was 60-150 m off sideways.

Tried and left out: distance from the growth of the outline (right on average, but only to 20-30 %, no gain); matching rocks by texture corners; laying one map over the other to recognise a place.

## Tools

| Command | Purpose |
|---|---|
| `python -m pytest tests` | all tests |
| `python -m app --video clip.mp4` | run the whole program on a recording; sends nothing unless `--server` is given |
| `python training/label.py`, `train.py`, `export.py`, `evaluate.py` | rebuild the network (needs PyTorch and SAM2) |
