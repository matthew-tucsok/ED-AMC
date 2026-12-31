# Elite Dangerous Advanced Mining Computer (ED-AMC)

Maps the asteroids of a ring while you fly, together with everybody else who uses it, and draws them over the game:
where each prospected rock is, what is in it, and whether you already mined it.

It looks at the screen, reads the game's journal files and reads (never sends) stick and throttle positions. It does not touch the game's memory or files.

**It needs a connection to the map server.** The map is built from what its players send, so ED-AMC works only while connected, in its current version, and if you agree to send what you map. It asks at the first start and sends nothing before that.
You get the shared map of the places you fly in. No pictures and no commander name are ever sent; [docs/PRIVACY.md](docs/PRIVACY.md) says what is kept and why, [docs/PROTOCOL.md](docs/PROTOCOL.md) lists every field.

> **Unofficial: use it at your own risk.** ED-AMC is a fan project. Frontier Developments did not make, check or approve it. It only looks at the screen and reads files the game writes for such programs. It sends no keys or clicks to the game,
> and does not change the game or read its memory. But Frontier alone decides what its rules allow, and what happens to an account. Read [their rules](https://www.frontier.co.uk/legal/frontier-code-of-conduct) and decide for yourself.

## What you need

* 64-bit Windows 10 (2004 or newer) or 11, and a graphics card with DirectX 12.
* A flat screen. **It does not work in VR.**

So far it has flown on one PC only: 2560 x 1440, the game in English with its normal orange HUD, the game's field of view at 60, a Lakon Type-11 and one other cockpit, a Ryzen 5800X with an RTX 3060 Ti.
Other set-ups may work less well or not at all. Please [tell](https://github.com/matthew-tucsok/ED-AMC/issues) what you find.

## Start

1. Get the installer from the [releases](https://github.com/matthew-tucsok/ED-AMC/releases/latest). It needs no administrator rights. Windows may warn that it does not know the publisher, because the installer is not signed; see [Is the download genuine?](#is-the-download-genuine)
   From the source instead: double-click **ED-AMC.bat**; that needs Python 3.12 and sets itself up at the first start. In the first minute after an update ED-AMC is still preparing itself.
2. Play in **borderless** or windowed mode. Friends see the overlay when you share the whole screen (not when you share only the game's window); `visible_in_recordings` in the settings file turns that off. A tray icon shows the mapper is running; leave it on, it waits until you drop into a ring.
3. Drop into a resource extraction site, turn **night vision on** (rocks cannot be found without it; the overlay warns when it is off) and **target the RES beacon**. The beacon is the origin of the map, and its distance gives the scale.
4. Fly and prospect. After firing a prospector, keep the limpet in view until a few seconds after it lands: that pins the rock's position. After a few seconds the status line at the top left changes from "waiting" to "mapping".

The server recognises a known site from its rocks, usually within one or two minutes of flying around. From then on the rocks of the shared map are shown too.

## Keys

| Key | Does |
|---|---|
| Ctrl+Alt+M | overlay on / off (mapping keeps running) |
| Ctrl+Alt+I | mineral icons / full names |
| Ctrl+Alt+A | markers: prospected rocks / all mapped rocks / none |
| Ctrl+Alt+B | small marks on the centres of the rocks / brackets around them |
| Ctrl+Alt+N | mini-map on / off |
| Ctrl+Alt+X | switch the "mined" mark of the rock ahead |
| Ctrl+Alt+R | route on / off |
| Ctrl+Shift+K / Ctrl+Shift+J | next rock of the route / the one before |
| Ctrl+Alt+O | atlas: every site you helped to map |

Keys and other settings are in `%LOCALAPPDATA%\ED-AMC\config.json`: `draw_on` (`graphics card` or `processor`: who draws the overlay), `server` (its address) and `invite` (a code, if the server wants one). The last two are easier to change under **Map server** in the tray menu.

If another program already uses one of the keys above, ED-AMC adds Shift to it (or Alt, where Shift is in it already) and says so at the start; the tray menu shows the keys that work.

## Reading the overlay

* **Bright, always with a card:** a rock with enough of something you look for, or a core of it. What else is in it does not matter: the game lets you tell your limpets which minerals to ignore.
  Choose the minerals, and the least percentage of each, under **Minerals to look for** in the tray menu or on the map website; both use the same list. It begins with Platinum and Osmium, 30 % each.
* **Grey: no need to go there again.** A rock you prospected and found poor (a tick), or one that is mined (a cross). To keep the view clear, only those within 5 km that no other mapped rock hides are marked, and the card
  (POOR, and what is in it) appears when you point at or close to the rock. `grey` in the settings file: `always` shows the marks at any distance, as does Ctrl+Alt+A (all mapped rocks).
* A mined rock: after 3 hours (laser) or 6 days (cracked core) it counts as full again and gets its normal mark back. Hollow mark: only a rough position.
* LOW, MED, HIGH: the material content the prospector reported (left out on poor rocks).
* Badge: the best mineral of that rock. Metals are ingots, gems are gems, ices are drops. Dimmed: not enough of it, or not on your list.
* Arrow at the edge of the view: a prospected, unmined rock with enough of what you look for outside it, the nearest six.
* Question mark behind a name: one other player reported this rock, and nobody has confirmed it yet.
* "~" in front of a distance: the rock was prospected but never measured well; its position is a rough guess.

"Mined" is worked out from the ore your refinery reports while you are near a prospected rock. If it picks the wrong one, point at the rock and press Ctrl+Alt+X.

## Flying a route

Plan a route on the map website and choose **Send to game**. ED-AMC fetches it within half a minute and draws it as soon as it has recognised the place: an orange line from the ship to the next rock,
which has an orange ring with its number and distance, and fainter lines to the three after it. The dots on the line are 250 m apart. When the next rock is out of view, an orange arrow shows which way to turn.
The mini-map shows the route too.

The next rock is due once you have been within 500 m of one and are 1 km away from it again. Ctrl+Shift+K goes on by hand, for example to leave one out.
**The line is straight and does not avoid rocks in the way. Fly by what you see.**

## Your account

You are a random player ID to the server. **Account** in the tray menu shows it, and there you can choose an alias, make a recovery code for another PC, download your data or delete it.

## The map website

**Open the map website** in the tray menu opens your sites in the browser, in 3D and with a route planner, and signs you in. If the server is still behind a login of its own, sign in there first and then choose it again.

## Another server

**Map server** in the tray menu holds the address and, if the server's owner gave you them, an invitation code and an access key. **Test** tells whether the server answers. Saving restarts ED-AMC.

## Updates

When a new version is available, ED-AMC tells you once and shows **Update to version ...** at the top of the tray menu. **The map server accepts only the current version:** until you update, the overlay stays off. If a version comes out while you are in a ring, you can finish the flight first. Choose **Update now**, and it downloads the update, checks it, installs it and restarts. Nothing is downloaded or installed until you do.
Settings, account and waiting flights stay.

The file comes from the releases of this repository, and the map server supplies its checksum. ED-AMC installs it only if the two match.

If you run ED-AMC from the source, update with `git pull`. The tray menu opens the download page instead.

**To remove it:** Windows settings > Apps. Your settings folder `%LOCALAPPDATA%\ED-AMC` stays; delete it by hand. To delete what the server keeps, use **Account > Delete my data** before that.

## Is the download genuine?

Only the releases page of this repository is the real source. The installers there are built by GitHub itself from the source you see ([release.yml](.github/workflows/release.yml)), out of packages with fixed checksums, and GitHub keeps a signed record of it.
With [GitHub's command-line program](https://cli.github.com) you can check a file against it: `gh attestation verify ED-AMC-setup-<version>.exe --repo matthew-tucsok/ED-AMC`

## When the server is away

If the connection breaks off while you fly, the overlay and the mapping go on; only new rocks from the shared map are missing, and the status line says so. The flight waits in the folder `outbox` beside the settings and is sent later.

If the server cannot be reached when you start ED-AMC, the overlay stays off until it answers.

## More

[docs/PIPELINE.md](docs/PIPELINE.md) explains how it works and how well it was measured to work.

Tests: `.venv\Scripts\python -m pytest tests`.

## Licence

Copyright © 2026 Matthew Tucsok. ED-AMC is free to use, and its source code is public. Under the [PolyForm Noncommercial License 1.0.0](LICENSE), you may use, change and share it for noncommercial purposes. Commercial use is not permitted. It comes without any warranty.

The installer includes other software under its own licences: [THIRD-PARTY.md](THIRD-PARTY.md). If you want to contribute, see [CONTRIBUTING.md](CONTRIBUTING.md).

ED-AMC is not made, endorsed or supported by Frontier Developments, who own Elite Dangerous and its trademarks. It has nothing to do with EDMC, the Elite Dangerous Market Connector.
