"""Installing a newer version: only the file that the map server describes, and nothing half done."""
import conftest  # noqa: F401
import hashlib
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import pytest
from test_app import qt  # noqa: F401
from app import config, update

DATA = bytes(range(256)) * 8000; SHA = hashlib.sha256(DATA).hexdigest()


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HOME", tmp_path); return tmp_path


@pytest.fixture
def files():
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            how = self.path.split("/")[1]
            if how == "moved":                            # as GitHub does it
                self.send_response(302); self.send_header("Location", "/good/x"); self.end_headers(); return
            self.send_response(404 if how == "none" else 200); self.send_header("Content-Length", str(len(DATA))); self.end_headers()
            try:
                if how == "slow":
                    for i in range(0, len(DATA), 20000):
                        self.wfile.write(DATA[i:i + 20000]); time.sleep(.02)
                else:
                    self.wfile.write({"false": DATA[:-1] + b"x", "short": DATA[:9999]}.get(how, DATA))
            except OSError:
                pass

        def log_message(self, *a): pass
    s = ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=s.serve_forever, daemon=True).start()
    yield lambda how: f"http://127.0.0.1:{s.server_port}/{how}/{{v}}.exe"
    s.shutdown()


def left(home):
    return sorted(f.name for f in (home / "update").iterdir())


def settle(qt, f):  # noqa: F811
    t = time.time()
    while not f() and time.time() - t < 5:
        qt.processEvents(); time.sleep(.01)
    return f()


def test_only_the_described_file_is_kept(home, files, monkeypatch):
    for how, why in (("false", "not the one"), ("short", "broke off"), ("none", "404")):
        with pytest.raises(OSError, match=why):
            update.fetch("99.0.0", SHA, files=files(how))
        assert left(home) == []
    with pytest.raises(OSError, match="cannot be reached"):
        update.fetch("99.0.0", SHA, files="http://127.0.0.1:9/{v}")
    with pytest.raises(update.Stopped):
        update.fetch("99.0.0", SHA, stop=lambda: True, files=files("good"))
    parts = []; f = update.fetch("99.0.0", SHA, parts.append, files=files("moved")); assert f.read_bytes() == DATA and parts[-1] == 1 and left(home) == ["ED-AMC-setup-99.0.0.exe"]
    monkeypatch.setattr(update, "MOST", 1000)
    with pytest.raises(OSError, match="too big"):
        update.fetch("99.0.1", SHA, files=files("good"))
    assert update.FILES.startswith("https://github.com/matthew-tucsok/ED-AMC/releases/")


def test_the_next_start_tells_what_became_of_it(home):
    assert update.outcome() is None; update.tidy()
    d = home / "update"; d.mkdir(); f = d / f"ED-AMC-setup-{update.VERSION}.exe"
    f.write_bytes(b""); assert update.outcome() == f"Updated to version {update.VERSION}."; update.tidy(); assert left(home) == []
    (d / "ED-AMC-setup-0.0.1.exe").write_bytes(b""); assert update.outcome() is None
    (d / "ED-AMC-setup-99.0.0.exe").write_bytes(b""); (d / "7.part").write_bytes(b""); assert "99.0.0 was not installed" in update.outcome(); update.tidy(); assert left(home) == []


def test_run_from_the_source_there_is_nothing_to_replace():
    assert not update.installed()


def test_an_installer_that_windows_refuses(home):
    f = home / "ED-AMC-setup-99.0.0.exe"; f.write_bytes(b"no program"); assert update.install(f) is False


def test_the_window(qt, home, files):  # noqa: F811
    gone, how = [], ["false"]
    w = update.Update("99.0.0", SHA, gone.append, lambda: True, lambda *a: update.fetch(*a, files=files(how[0])))
    w.show(); assert "flight is saved" in w.text.text() and w.bar.isHidden()
    w.yes.click(); assert not w.yes.isEnabled() and settle(qt, w.yes.isEnabled) and "Nothing was changed" in w.text.text() and not gone and left(home) == []
    how[0] = "slow"; w.yes.click(); assert settle(qt, lambda: 0 < w.bar.value() < 500)
    w.no.click(); assert w.yes.isEnabled() and not w.isVisible() and settle(qt, lambda: left(home) == []) and not gone
    w.show(); assert "is available" in w.text.text(); how[0] = "good"; w.yes.click(); assert settle(qt, lambda: gone) and gone == [home / "update" / "ED-AMC-setup-99.0.0.exe"]
