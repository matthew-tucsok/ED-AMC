"""The way to a map server behind a login: the access key, what is never sent on, the server window and the website button."""
import conftest  # noqa: F401
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import pytest
from edmapper.link import Link, Locked, Offline, access, http, set_access

KEY = ("abc.access", "s3cret")


@pytest.fixture
def gate():
    """A map server with a login in front, and the login page somewhere else."""
    seen = dict(gate=[], login=[])

    class Login(BaseHTTPRequestHandler):
        def do_GET(self):
            seen["login"].append(dict(self.headers)); self.send_response(200); self.end_headers(); self.wfile.write(b"<html>who are you?")
        do_POST = do_GET
        def log_message(self, *a): pass

    class Gate(Login):
        def do_GET(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0)); seen["gate"].append((self.path, dict(self.headers)))
            how, h = self.server.how, self.headers
            if how == "open" or (h.get("CF-Access-Client-Id"), h.get("CF-Access-Client-Secret")) == KEY:
                a = {"/health": dict(ok=True, protocol=1), "/v1/account": dict(token="t1"), "/v1/account/ticket": dict(path=self.server.path_)}.get(self.path, {})
                self.send_response(200); self.end_headers(); self.wfile.write(json.dumps(a).encode()); return
            code = int(how[:3]); self.send_response(code)
            if code == 302:
                self.send_header("Location", f"http://localhost:{login.server_port}/login")
            self.end_headers()
            # "401 json": what Cloudflare tells a program that asks for JSON; "401 ours": the map server itself
            self.wfile.write({"json": json.dumps(dict(message="Unauthorized.", status_code=code, aud="0", ray_id="0")).encode(),
                              "ours": b'{"error": "unknown account"}'}.get(how[4:], b"<html>no"))
        do_POST = do_GET
    login, g = ThreadingHTTPServer(("127.0.0.1", 0), Login), ThreadingHTTPServer(("127.0.0.1", 0), Gate)
    g.how, g.path_, g.seen, g.url = "302", "/#enter=a-B_9", seen, f"http://127.0.0.1:{g.server_port}"
    for s in (login, g):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    yield g
    for s in (login, g):
        s.shutdown(); s.server_close()


def test_the_token_goes_nowhere_else(gate):
    for m in ("GET", "POST"):
        with pytest.raises(Locked):
            http(gate.url)(m, "/v1/sites", None if m == "GET" else {}, "my-token")
    gate.how = "403"
    with pytest.raises(Locked):
        http(gate.url, ("abc.access", "wrong"))("GET", "/health")
    assert len(gate.seen["gate"]) == 3 and not gate.seen["login"]


def test_the_lock_is_not_taken_for_the_server(gate, tmp_path):
    from app.server import look
    for how, word in (("401 json", "wrong"), ("403 json", "No rule"), ("403", "No rule"), ("302", "No rule")):
        gate.how = how
        t = look(gate.url, ("abc.access", "wrong")); assert "locked" in t and word in t, (how, t)
        L = Link(gate.url, tmp_path); assert L.sync(dict(visit="a" * 32)) is None and "Map server" in L.note, how
    assert "needs an access key" in look(gate.url, None)
    gate.how = "401 ours"; assert http(gate.url)("GET", "/v1/account") == (401, {"error": "unknown account"})


def test_the_key_opens_this_server_only(gate, tmp_path):
    L = Link(gate.url, tmp_path)
    assert L.sync(dict(visit="a" * 32)) is None and "Map server" in L.note and not L.token
    set_access(tmp_path, gate.url, KEY)
    assert access(tmp_path, gate.url) == KEY and access(tmp_path, "https://b") is None
    L = Link(gate.url, tmp_path); assert L.sync(dict(visit="a" * 32)) == {} and L.note == "online"
    assert L.website() == gate.url + "/#enter=a-B_9"
    gate.path_ = "@evil.example/#enter=x"
    with pytest.raises(Offline):
        L.website()
    set_access(tmp_path, gate.url, None); assert access(tmp_path, gate.url) is None
    for bad in (("a\r\nX: y", "b"), ("a", "ü"), ("", "b")):
        with pytest.raises(ValueError):
            http("https://a", bad)


@pytest.fixture(scope="module")
def qt():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def settle(qt, f, s=5):
    t = time.time()
    while not f() and time.time() - t < s:
        qt.processEvents(); time.sleep(.01)
    return f()


def test_server_window(qt, gate, tmp_path, monkeypatch):
    from app import config
    from app.server import Server
    monkeypatch.setattr(config, "HOME", tmp_path / "home"); cfg, again = dict(config.DEFAULT), []
    w = Server(cfg, lambda: again.append(1)); w.url.setText(gate.url + "/ ")
    w.test.click(); assert settle(qt, lambda: "needs an access key" in w.text.text())
    w.id.setText("CF-Access-Client-Id: abc.access"); w.save(); assert "two parts" in w.text.text() and not again
    w.secret.setText("wrong"); w.test.click(); assert settle(qt, lambda: "No rule" in w.text.text())
    w.secret.setText(' "CF-Access-Client-Secret: s3cret" '); w.test.click(); assert settle(qt, lambda: w.text.text() == "The map server answers.")
    w.invite.setText(" code "); w.keep.click()
    c = config.load(); assert again == [1] and c["server"] == gate.url and c["invite"] == "code" and access(config.HOME, gate.url) == KEY and "s3cret" not in (config.HOME / "config.json").read_text()
    w = Server(c, None); assert w.id.text() == KEY[0] and w.secret.text() == KEY[1]
    for u in ("http://example.org", "nonsense", ""):
        w.url.setText(u); w.save(); assert "Not possible" in w.text.text()
    assert config.load()["server"] == gate.url


def test_website_button(qt, monkeypatch):
    from app import server
    opened, told = [], []; monkeypatch.setattr(server.webbrowser, "open", opened.append)

    class L:
        def website(s): return "https://a/#enter=x"

    class Bad:
        def website(s): raise Offline("locked")
    for link in (L(), Bad(), None):
        w = server.Website(lambda: link); w.trouble.connect(told.append); n = len(opened) + len(told); w.open(); assert settle(qt, lambda: len(opened) + len(told) > n)
    assert opened == ["https://a/#enter=x"] and "locked" in told[0] and "no map server" in told[1]


def test_a_newer_version_is_told_once(gate, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from app import config, news
    app = QApplication.instance() or QApplication([]); monkeypatch.setattr(config, "HOME", tmp_path); monkeypatch.setattr(news, "http", lambda url, key: lambda *a: said)      # noqa: F841
    assert news.newer("99.0.0") and news.newer("4.10.0", "4.9.9") and not any(news.newer(v) for v in (news.VERSION, "0.0.1", "99", "1e9.0.0", "99.0.0; rm", None, 99, "99.0.0\n"))
    n, got = news.News("https://x"), []; m = news.News("https://x"); m.start(); told = []; m.found.connect(lambda *a: told.append(a)); n.found.connect(lambda *a: got.append(a))
    for said in ((200, dict(client="98.0.0")), (200, dict(client="98.0.0")), (200, {}), (500, {}), (200, dict(client="99.0.0", sha256="AB" * 32)), (200, dict(client="99.0.1", sha256="ab" * 32))):
        n.ask()
    assert got == [("98.0.0", ""), ("99.0.0", ""), ("99.0.1", "ab" * 32)] and news.PAGE.startswith("https://github.com/")
    m.hurry(); t = time.time()                                                               # the server wants a newer version: not after 20 s, but now
    while not told and time.time() - t < 3:
        app.processEvents(); time.sleep(.01)
    assert told == got[-1:]; m.close()
