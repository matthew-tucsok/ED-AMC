# What ED-AMC sends, and what it gets back

ED-AMC works only with a connection to the map server. Nothing is sent before you agreed to that at the first start. Everything goes to one address, the `server` in the settings file, over HTTPS. Only a server on your own PC may be reached without.

## Never sent

Pictures, sound, your commander name, your Frontier account, your credits or cargo, the chat, anything from outside a ring.

Like every web server, the map server sees your internet address while you are connected.

## Account

`POST /v1/account` `{invite, app}` gives a random secret token. It lies in `account.json` in the settings folder, and every later message carries it. Whoever has the file can act as you.
Every message also names the version of ED-AMC (`User-Agent: ED-AMC/4.1.1`). The server turns older versions than the newest one away with error 426, except for `GET /v1/account`, `GET /v1/account/data` and `DELETE /v1/account`: your data is yours with any version.
The server gives the account a random player ID such as `K7QM-2F9X`, which is not a secret, and knows no name and no e-mail.

| Request | Does |
|---|---|
| `GET /v1/account` | player ID, alias, since when, number of flights, whether there is a recovery code, whether you are blocked |
| `PATCH /v1/account` `{alias}` | sets the alias, or removes it with null. 2 to 24 letters, digits, spaces or `- _ . '`; each only once |
| `POST /v1/account/recovery` | a new recovery code; the one before stops working |
| `POST /v1/account/recover` `{code}` | a token for that account on another PC |
| `GET /v1/account/data` | everything that is kept about you |
| `DELETE /v1/account` | deletes the account with every flight it sent |
| `POST /v1/account/ticket` | the address that opens the map website signed in as you; works once, for two minutes |

If you entered an access key under **Map server**, every message to that server also carries it, as `CF-Access-Client-Id` and `CF-Access-Client-Secret`. It lies in `access.json` in the settings folder.
ED-AMC never follows a server that sends it to another address, so neither secret can end up there.

What it is kept for, and for how long: [PRIVACY.md](PRIVACY.md).

## A flight

`POST /v1/visit`, JSON packed with gzip, every 6 to 60 seconds while you map, and once more at the end with `final: true`. Each message holds the whole flight so far, so a
lost one does no harm. Usual size: under 50 kB unpacked.

| Field | Meaning |
|---|---|
| `v`, `app` | version of this protocol (1) and of ED-AMC |
| `now` | the PC's clock, so that the server can work out the difference to its own |
| `visit`, `after` | random id of this flight, and of the one before it when the mapper had to begin anew in the middle |
| `system`, `system_name`, `pos`, `body`, `site`, `ring` | where: from the game's journal. `ring`: kind, reserve, and how fast the ring turns |
| `t0`, `t1` | begin and end of the flight so far |
| `f` | focal length of the pictures the outlines come from, in pixels |
| `rocks` | the rocks this flight measured itself, see below |
| `looks` | up to 60 moments, chosen to differ from each other: time, the ship's place, its attitude, and the rocks in view as (x, y, radius) in whole pixels |
| `stars` | up to 400 star directions with how often each was seen. They tell how the ship's frame lies to that of other flights |
| `gone` | rocks of the shared map that are not where they should be |
| `have`, `sky` | what of the last answer is still known, so that the server need not repeat it |

A rock: `id` within the flight, `X` its place in metres from the beacon, `cov` how sure that is (six numbers of the covariance), `when` that place was measured, `seen` last,
`r` radius, `n` number of looks, `rough` when the place is only a guess, `same` the id of the shared rock it was taken for, `prospects` and `mined`.

`prospects`: `uid, t, materials {name: percent}, content, core, remaining, confidence` (how sure it is that the result belongs to this rock).
`mined`: `uid, t0, t1, kind (laser, core, manual, clear), tons, what {name: tons}`.

Places are written in the flight's own star frame: the axes stand still against the stars, the beacon is the origin. The rocks move slowly in it, because the ring turns; that is why each
has its own `when`.

## The answer

`{known: false, wait}` until the server knows where you are. `wait` is the number of seconds until the next message is welcome. At a place nobody has mapped before
it adds `new: true`, `site`, `Q` as below and `names`: what your own prospected rocks are called on the map, so that a route from the website can be shown. Once it knows:

| Field | Meaning |
|---|---|
| `site` | id and name of the place |
| `Q` | rotation from this flight's frame at `t0` to that of the site |
| `w`, `w_info` | how the ring turns, and how sure that is |
| `fitted`, `matched` | whether the turn has been worked out finely, and how many of your rocks are on the shared map |
| `rev`, `rocks` | the shared rocks near you, only when they changed. `sure` is false while nobody else has confirmed a rock; the overlay then shows a question mark |
| `stars` | the known stars of this system, once |

## The list of minerals, and the route

Shared between the website and the game. While ED-AMC runs, it asks `GET /v1/desk` every 8 seconds in a ring and every 30 seconds elsewhere, and gets `{wanted, route}`, each null until there is one.

| Request | Does |
|---|---|
| `POST /v1/desk` `{wanted: {name: percent}}` | what you look for, and the least percentage of each |
| `POST /v1/desk` `{route: null}` | forgets the route |

A route has `id`, `t` when it was made, `site`, `name`, and `stops`: the `uid` of each rock, its place `X` in the frame of the site and its radius `r`. The website makes it from rocks you may see there anyway.
How far along a route you are stays on your PC (`route.json`).

## The ship on the map page

While you have the map page open, or another player at the same site has, and only then, the answer to `GET /v1/desk` has `watched: true`. ED-AMC then sends `POST /v1/here` `{site, X, to}` every 2 seconds: the place, where your ship is in its frame, and where its nose points.
It stops when an answer says `watched: false`, which happens 20 seconds after the page was closed or hidden. The server keeps only the last one, in memory, and never writes it down.
Your page gets your ship, and the ships of other players who are at the same site while you are there, without player ID or alias. They see yours in the same way. The server decides who is at a site by the flights it has recognised. Nobody sees ships at a site he is not at.

## The rest

`GET /v1/sites` lists the places you helped to map, `GET /v1/site/<id>` gives the rocks of one of them. `GET /health` says whether the server runs, which version of ED-AMC is the newest (`client`), and the SHA-256 checksum of its installer (`sha256`).

Errors come as `{error}`: 401 unknown account, 409 somebody else has this alias, 413 and 422 the message cannot be used, 426 ED-AMC has to be updated, 429 too many requests.

## When the server is away

The flight is written to the folder `outbox` in the settings folder and sent later, the last 50 of them. If the connection breaks off, the overlay and the mapping go on without new rocks from the map. If there is none at the start, the overlay stays off until the server answers.
The same goes for a flight during which a newer version comes out: it goes on until the ship leaves the ring, and is sent after the update.

## What others see

The rocks, contents and minings, never who found them. Your flights show up for others 15 minutes after they were sent, and times are rounded to the hour, so that nobody can find you by them.
