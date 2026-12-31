"""The line to the map server. Sends what a flight saw and brings back the rocks of the place, once the server has recognised it.

What is sent is written down in docs/PROTOCOL.md. A flight that could not be sent waits in the folder `outbox` until it can."""
import gzip
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit
from . import PROTOCOL, VERSION

TIMEOUT = 25.0                        # s: recognising a place takes the server a few seconds
KEEP = 50                             # flights that wait for the server at most


class Offline(Exception):
    """No answer, or none that helps: try again later."""


class Refused(Exception):
    """The server will not take this, now or later."""


class Locked(Offline):
    """Something in front of the server asks for a login. code: what it answered."""
    def __init__(self, code=0):
        super().__init__("locked - see Map server in the tray menu"); self.code = code


class Shut(Offline):
    """The server answers, but not to this player as things are: no such account, blocked, or no invitation."""


class Old(Shut):
    """The server wants a newer version of this program."""
    def __init__(self):
        super().__init__("update needed - see the tray menu")


def shut(code, why):
    """The right exception for an answer that is no use now."""
    return Old() if code == 426 else (Shut if code in (401, 403) else Offline)(why)


class Stay(urllib.request.HTTPRedirectHandler):
    """Go nowhere else: the account's token would be sent along."""
    def redirect_request(self, *a):
        return None


def read(f):
    """The dict in a JSON file; empty when there is none."""
    try:
        b = json.loads(Path(f).read_text(encoding="utf-8"))
        return b if isinstance(b, dict) else {}
    except (OSError, ValueError):
        return {}


def write(f, data):
    t = Path(f).with_suffix(".tmp")
    t.write_bytes(data)
    os.replace(t, f)


def access(home, url):
    """(id, secret) of the key to the login in front of this server, or None. One per server, so that no other server ever gets it."""
    k = read(Path(home) / "access.json").get(url)
    return tuple(k) if isinstance(k, list) and len(k) == 2 else None


def set_access(home, url, key):
    f = Path(home) / "access.json"; b = read(f)
    b.pop(url, None) if key is None else b.update({url: list(key)})
    if b or f.exists():
        write(f, json.dumps(b).encode())


def http(url, key=None):
    """A function (method, path, body or None, token) -> (status, answer) that talks to a server. key: see access()."""
    p = urlsplit(url)
    if p.scheme != "https" and p.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("the map server must be reached over https")
    if key and not all(re.fullmatch(r"[!-~]{1,300}", x) for x in key):
        raise ValueError("the access key has characters that cannot belong to it")
    base, go = url.rstrip("/"), urllib.request.build_opener(Stay)

    def send(method, path, body=None, token=None):
        h = {"Accept": "application/json", "User-Agent": f"ED-AMC/{VERSION}"}
        if token:
            h["Authorization"] = "Bearer " + token
        if key:                                          # Cloudflare Access; other servers do not mind
            h["CF-Access-Client-Id"], h["CF-Access-Client-Secret"] = key
        d = None
        if body is not None:
            d, h["Content-Type"], h["Content-Encoding"] = gzip.compress(json.dumps(body, separators=(",", ":")).encode(), 5), "application/json", "gzip"
        try:
            with go.open(urllib.request.Request(base + path, d, h, method=method), timeout=TIMEOUT) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                a = json.loads(e.read() or b"{}")
            except ValueError:
                a = {}
            a = a if isinstance(a, dict) else {}
            # our server always gives an "error"; Cloudflare's lock answers in JSON too, but without one
            if 300 <= e.code < 400 or e.code in (401, 403) and "error" not in a:
                raise Locked(e.code) from None
            return e.code, a
        except (OSError, ValueError) as e:
            raise Offline(str(e)) from None
    return send


class Link:
    def __init__(self, url, home, invite=None, send=None):
        self.home, self.invite, self._out = Path(home), invite, send or http(url, access(home, url))
        self.box = self.home / "outbox"
        self.box.mkdir(parents=True, exist_ok=True)
        self.file = self.home / "account.json"           # one per server: the token of another one is worth nothing here
        self.url, self.lock, self.token = url, threading.Lock(), None
        self._read()
        self.current = None                              # the running flight: the engine sends that one itself
        self.note = "connecting"                         # for the status panel
        self.stop = threading.Event()

    # ------------------------------------------------------------------ talking
    def send(self, *a):
        try:
            return self._out(*a)
        except Locked as e:
            self.note = str(e)
            raise

    def _read(self):
        """The token as the file has it now: the account window and the mapping process use the same one. Empty: the player deleted the account."""
        self.token = read(self.file).get(self.url, self.token)
        return self.token

    def _note(self, token):
        """Write the token down; None: strike it out."""
        b = read(self.file)
        b.pop(self.url, None) if token is None else b.update({self.url: token})
        write(self.file, json.dumps(b).encode()); self.token = token

    def ask(self, method, path, body=None):
        if self._read() is None:
            self._join()
        if self.token == "":
            self.note = "you deleted your account"
            raise Shut(self.note)
        code, a = self.send(method, path, body, self.token)
        if code == 200:
            self.note = "online"
            return a
        # never a new account in secret: the player may have deleted this one from another PC
        why = "unknown account - see Account in the tray menu" if code == 401 else str(Old()) if code == 426 else str(a.get("error", f"error {code}"))[:200]
        if code != 409 and path != "/v1/account":
            self.note = why
        if code in (400, 409, 413, 422):
            raise Refused(why)
        raise shut(code, why)

    def _join(self):
        """Get an account. Only one of the two processes does it, the other then finds the token in the file."""
        lock = self.file.with_suffix(".lock")
        with self.lock:
            for _ in range(300):
                try:
                    os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
                    break
                except OSError:
                    try:
                        if time.time() - lock.stat().st_mtime > 60:      # left behind by a crash
                            lock.unlink(missing_ok=True)
                    except OSError:
                        pass
                    time.sleep(.1)
            else:
                raise Offline("busy")
            try:
                if self._read() is not None:
                    return
                code, a = self.send("POST", "/v1/account", dict(invite=self.invite, app=VERSION), None)
                if code != 200:
                    e = shut(code, str(a.get("error", f"error {code}"))[:200]); self.note = str(e)
                    raise e
                self._note(a["token"])
            finally:
                lock.unlink(missing_ok=True)

    def sync(self, flight):
        """Send the state of a flight. Returns the server's answer, or None when it cannot be reached."""
        try:
            return self.ask("POST", "/v1/visit", dict(flight, v=PROTOCOL, app=VERSION, now=time.time()))
        except Offline as e:
            if self.note in ("online", "connecting"):
                self.note = "offline"
            self.why = str(e)
        except Refused as e:
            self.why = str(e)
        return None

    # ------------------------------------------------------------------ flights that wait
    def keep(self, flight):
        """Write a flight down, so that neither a crash nor a server that is away loses it."""
        if self._read() == "":
            return
        write(self.box / (flight["visit"] + ".gz"), gzip.compress(json.dumps(flight, separators=(",", ":")).encode(), 5))
        old = sorted(self.box.glob("*.gz"), key=lambda f: f.stat().st_mtime)
        for f in old[:-KEEP]:
            f.unlink(missing_ok=True)

    def flush(self):
        """Send every finished flight that still waits. Returns how many went out."""
        n = 0
        if self._read() == "":
            return n
        for f in sorted(self.box.glob("*.gz"), key=lambda f: f.stat().st_mtime):
            if f.stem == self.current:
                continue
            try:
                flight = json.loads(gzip.decompress(f.read_bytes()))
            except (OSError, ValueError, EOFError):
                f.replace(f.with_suffix(".broken"))
                continue
            try:
                self.ask("POST", "/v1/visit", dict(flight, final=True, v=PROTOCOL, app=VERSION, now=time.time()))
            except Offline:
                break
            except Refused:
                f.replace(f.with_suffix(".refused"))
                continue
            f.unlink(missing_ok=True)
            n += 1
        return n

    def start(self, every=15.0):
        """Keep sending what waits, beside everything else."""
        def go():
            while not self.stop.wait(every):
                try:
                    self.flush()
                except Exception as e:                   # never the reason for the mapper to stop
                    self.note = f"sending failed: {type(e).__name__}"
        threading.Thread(target=go, daemon=True).start()
        return self

    # ------------------------------------------------------------------ the atlas
    def sites(self):
        return self.ask("GET", "/v1/sites")["sites"]

    def site(self, uid):
        return self.ask("GET", f"/v1/site/{uid}")["rocks"]

    def desk(self, **change):
        """dict(wanted={mineral: least percent} or None, route or None), after changing one of them if asked to."""
        return self.ask("POST", "/v1/desk", change) if change else self.ask("GET", "/v1/desk")

    def here(self, site, X, to):
        """Tell the player's own map page, which is open, where the ship is. True as long as it goes on looking."""
        return self.ask("POST", "/v1/here", dict(site=site, X=X, to=to)).get("watched") is True

    def website(self):
        """The address of the map website, signed in: it works once, for two minutes."""
        p = self.ask("POST", "/v1/account/ticket")["path"]
        if not re.fullmatch(r"/#enter=[\w-]+", p):
            raise Offline("strange answer")
        return self.url.rstrip("/") + p

    # ------------------------------------------------------------------ the player's account
    def me(self):
        """dict(player, alias, created, blocked, recovery, flights)"""
        return self.ask("GET", "/v1/account")

    def rename(self, alias):
        return self.ask("PATCH", "/v1/account", dict(alias=alias or None))["alias"]

    def recovery(self):
        """A new code that brings the account to another PC. The one before it stops working."""
        return self.ask("POST", "/v1/account/recovery")["code"]

    def recover(self, code):
        c, a = self.send("POST", "/v1/account/recover", dict(code=code), None)
        if c == 426:
            raise Old()
        if c != 200:
            raise Refused(str(a.get("error", f"error {c}"))[:200])
        self._note(a["token"])

    def data(self):
        """Everything the server keeps about the player."""
        return self.ask("GET", "/v1/account/data")

    def forget_me(self):
        """Delete the account and everything it sent, and what still waits here. Nothing goes out any more until come_back()."""
        if self._read():
            code, a = self.send("DELETE", "/v1/account", None, self.token)
            if code not in (200, 401):                   # 401: gone already
                raise Offline(str(a.get("error", f"error {code}"))[:200])
        self._note("")
        for f in self.box.iterdir():
            f.unlink(missing_ok=True)

    def come_back(self):
        """The player agreed again after deleting the account."""
        if self._read() == "":
            self._note(None)

    def start_anew(self):
        """The server does not know the account any more, and the player wants a new one."""
        self._note(None); self._join()
