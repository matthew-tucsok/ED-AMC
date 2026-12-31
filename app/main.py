"""Start ED-AMC, the Elite Dangerous Advanced Mining Computer.
                     python -m app            follows the running game
                     python -m app --video X    plays a recording as if it were the game (nothing is sent unless --server is given)"""
import argparse
import multiprocessing as mp
import signal
import subprocess
import sys
import time
from multiprocessing import shared_memory
import numpy as np


def start(args):
    from . import config
    from .worker import SHAPE, main as worker
    cfg = config.load()
    config.HOME.mkdir(parents=True, exist_ok=True)
    server = (args.server or cfg["server"], cfg["invite"]) if args.server or not args.video else None
    if server is not None:
        from edmapper.link import Link
        Link(server[0], config.HOME, server[1]).come_back()
    shm = shared_memory.SharedMemory(create=True, size=int(np.prod(SHAPE)))
    ready, stop, cmds = mp.Value("d", 0.0), mp.Event(), mp.Queue()
    a, b = mp.Pipe(False)
    fixed = ("Replay", "Replay A Ring", "Replayed site") if args.video and not args.journal else None
    pr = mp.Process(target=worker, args=(shm.name, ready, b, cmds, str(config.HOME), args.journal, fixed, stop, server), daemon=False)
    pr.start()
    return cfg, server, shm, ready, stop, cmds, a, pr


def agree(cfg, server=None):
    """Asked before anything is sent: the shared map comes from its players, so ED-AMC works only for those who send what they map. True if the player agrees."""
    from html import escape
    from PySide6.QtWidgets import QMessageBox
    from . import config
    url = escape((server or cfg["server"]).rstrip("/"), quote=True)
    m = QMessageBox(QMessageBox.Information, "ED-AMC", "<b>ED-AMC uses a shared map</b>")
    m.setInformativeText("All players build the map together, so ED-AMC works only while it is connected to the map server and sends what you map.<br><br>"
                         f"<b>It sends to {url}:</b><ul><li>your star system, ring and mining site, and when you were there</li><li>the asteroids you see, prospect and mine</li>"
                         "<li>your ship's path among them, and outlines of asteroids as numbers</li>"
                         "<li>your ship's live position, which other players see only while they are at the same site, without your name</li><li>the minerals you look for</li></ul>"
                         "It never sends your commander name or screenshots. Your data is stored under a random player ID. You can download or delete it at any time under Account in the tray menu.<br><br>"
                         f"By choosing <b>Agree and continue</b>, you accept the <a href='{url}/terms'>Terms of Service</a> and the <a href='{url}/privacy'>Privacy Policy</a>.")
    yes = m.addButton("Agree and continue", QMessageBox.AcceptRole); no = m.addButton("Quit", QMessageBox.RejectRole)
    other = None if server else m.addButton("Another server...", QMessageBox.ActionRole)
    m.setEscapeButton(no); m.exec()
    if other is not None and m.clickedButton() is other:
        from .server import Server
        Server(cfg, None).exec()
        return agree(cfg)
    if m.clickedButton() is not yes:
        return False
    cfg["share"] = True; config.save(cfg)
    return True


def session(what):
    """When the program was started and stopped, to find the change in a recording."""
    from . import config
    config.HOME.mkdir(parents=True, exist_ok=True)
    with open(config.HOME / "sessions.log", "a", encoding="utf-8") as f:
        f.write(f"{time.time():.2f} {time.strftime('%F %T')} {what}\n")


def main():
    ap = argparse.ArgumentParser(prog="app")
    ap.add_argument("--video"); ap.add_argument("--start", type=float, default=0); ap.add_argument("--speed", type=float, default=1)
    ap.add_argument("--server", help="address of the map server, instead of the one in the settings"); ap.add_argument("--journal"); ap.add_argument("--atlas", action="store_true", help="open the atlas at start")
    ap.add_argument("--seconds", type=float, help="stop after this long (tests)"); ap.add_argument("--shot", help="folder for test screenshots of a replay")
    args = ap.parse_args()
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtWidgets import QApplication, QLabel
    from PySide6.QtCore import QTimer
    from . import config
    from .account import Account
    from .atlas import Atlas
    from .capture import Screen, Video
    from .desk import Desk
    from .news import News
    from .overlay import Hotkeys, Overlay, Tray
    from .server import Server, Website
    from .tracker import Live
    from .update import Update, install, installed, outcome, tidy
    from .wanted import Wanted
    lock = shared_memory
    if not args.video:                                      # one instance only
        try:
            lock = shared_memory.SharedMemory(name="edamc_single", create=True, size=8)
        except FileExistsError:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, "ED-AMC is already running. Look for its icon in the task bar's tray.", "ED-AMC", 0x40)
            return 1
    halt = config.HOME / "quit"                             # creating this file ends the mapper as the tray menu does: the map is saved first
    if not args.video:
        halt.unlink(missing_ok=True); session("start")
    app = QApplication(sys.argv[:1]); app.setQuitOnLastWindowClosed(False)
    if not args.video and config.load()["share"] is not True and not agree(config.load(), args.server):
        session("stop: not agreed")
        return 0
    cfg, server, shm, ready, stop, cmds, conn, pr = start(args)
    buf = np.ndarray((1010, 2048, 3), np.uint8, shm.buf)
    src = Video(args.video, args.start, args.speed) if args.video else Screen(log=session)
    hands = None
    if not args.video:                                      # the stick tells how the ship is about to turn
        from edmapper.motion import Motion
        hands = Motion(); hands.start()
    live = Live(src, buf, ready, conn, cfg["fps"], hands); live.start()
    rect, screen = None, None
    if args.video:                                          # a plain window plays the game's part
        g = app.primaryScreen().availableGeometry(); w = min(g.width(), int(g.height() * 16 / 9)); rect = (g.x(), g.y(), w, int(w * 9 / 16))
        screen = QLabel(); screen.setWindowTitle("Replay"); screen.setGeometry(*rect); screen.setScaledContents(True)
        if not args.shot:
            screen.show()
    ov = Overlay(live, cfg, cmds, rect)
    atlas, account, again, update = [], [], [], []          # again: None to start once more, or an installer to run

    def line():
        from edmapper.link import Link
        return None if server is None else Link(server[0], config.HOME, server[1])

    def open_account():
        if not account:
            account.append(Account(line(), cfg))
        account[0].show(); account[0].raise_(); account[0].activateWindow()

    def open_atlas():
        if not atlas:
            atlas.append(Atlas(line(), cfg))
        atlas[0].show(); atlas[0].raise_(); atlas[0].activateWindow()

    def restart():
        again.append(None); app.quit()

    def open_server():
        Server(cfg, None if args.server or args.video else restart).exec()

    desk = ov.desk = Desk(line(), cfg, live, ov.say); desk.start()

    def open_wanted():
        Wanted(cfg, desk.look_for, desk.link is not None).exec()

    def act(n):
        open_atlas() if n == "atlas" else ov.action(n)
    hk = Hotkeys(cfg["keys"], act); app.installNativeEventFilter(hk)
    busy = "; ".join(hk.moved + [f"none for {f}" for f in hk.failed])
    if busy:
        session("hotkeys used by other programs: " + busy)
    website = Website(line)
    tray = Tray(ov, open_atlas, website.open, open_account, open_server, app.quit, open_wanted, hk.keys)
    if busy:
        tray.showMessage("ED-AMC", f"Another program uses some hotkeys. {busy}")
    website.trouble.connect(lambda t: tray.showMessage("ED-AMC", t))
    news = News(server[0] if server is not None and not args.video else None)

    def newer(v, sha):
        def show():
            if not sha or not installed():                  # not known whether the file is genuine, or run from the source
                return news.open()
            if not update or update[0].v != v:
                update[:] = [Update(v, sha, lambda f: (again.append(f), app.quit()), lambda: bool(live.state.get("in_ring")))]
            update[0].show(); update[0].raise_(); update[0].activateWindow()
        tray.offer(v, show, desk.old)
    news.found.connect(newer); news.start()
    if not args.video:
        result = outcome()
        if result:
            session(result); tray.showMessage("ED-AMC", result)
        QTimer.singleShot(60000, lambda: update or tidy())  # by then the installer has ended
    if args.atlas:
        open_atlas()
    t0, shots = time.time(), []
    count, told = [0, 0, 0], [time.time()]

    def pace():
        """One line a minute in overlay.log: how smoothly it runs in the game and how far off the marks were because of turning."""
        n, dt = [live.frames, live.quicks, ov.paints], time.time() - told[0]
        a, b, c = ((x - y) / dt for x, y in zip(n, count))
        count[:], told[0] = n, time.time()
        off = [(w, q) for w, q in list(live.off)]; live.off.clear()
        if not live.state.get("in_ring") or not off:
            return
        txt = " | ".join(f"{lo}-{hi} deg/s: {np.median(k):.1f}/{np.percentile(k, 90):.1f} px ({len(k)})" for lo, hi in ((0, 3), (3, 12), (12, 30), (30, 999)) for k in [[q for w, q in off if lo <= w < hi]] if len(k) > 9)
        f = config.HOME / "overlay.log"
        with open(f, "a" if f.exists() and f.stat().st_size < 1e6 else "w", encoding="utf-8") as o:
            o.write(f"{time.strftime('%F %T')} pictures {a:.0f}/s, attitudes {b:.0f}/s, paints {c:.0f}/s of {ov.paint_ms:.1f} ms on the {'graphics card' if type(ov.pane).__name__ == 'Glass' else 'processor'}, screen {1/ov.beat.period:.0f} Hz, mapper {live.state.get('ms', 0):.0f} ms, stick model {'yes' if live.head.B is not None else 'no'} | off, half/nine in ten under: {txt}\n")

    said = []

    def connection():
        """Outside the overlay as well: why it shows nothing, once for each reason."""
        if desk.old:
            news.hurry()                                    # its message then leads to the update
        elif desk.open:
            if said:
                said.clear(); tray.showMessage("ED-AMC", "Connected to the map server.")
        elif (desk.shut or time.time() - t0 > 40) and desk.why not in said:
            said.append(desk.why); tray.showMessage("ED-AMC", f"Not connected: {desk.why}. ED-AMC works only with a connection to the map server.")

    def second():
        connection()
        if not pr.is_alive():
            live.state = dict(live.state, status="mapping process stopped - see mapper.log", in_ring=False)
        if args.shot and src.last is not None and int(time.time() - t0) % 5 == 0 and len(shots) < 40:
            im = np.ascontiguousarray(src.last[..., ::-1]); q = QImage(im.data, 2048, 1152, 2048 * 3, QImage.Format_RGB888).copy()
            p = QPainter(q); p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing); p.scale(2048 / ov.width(), 2048 / ov.width()); ov.paint(p, live.last_grab); p.end()
            f = f"{args.shot}/shot_{int(time.time() - t0):03d}.jpg"; q.save(f, quality=90); shots.append(f)
        if time.time() - told[0] > (10 if args.video else 60):
            pace()
        if (args.seconds and time.time() - t0 > args.seconds) or getattr(src, "over", False) or stop.is_set() or (not args.video and halt.exists()):
            app.quit()
    clock = QTimer(timeout=second); clock.start(1000)
    if screen is not None:
        def play():
            if src.last is not None:
                f = src.last
                from PySide6.QtGui import QPixmap
                screen.setPixmap(QPixmap.fromImage(QImage(f.data, f.shape[1], f.shape[0], f.strides[0], QImage.Format_BGR888)))
        pt = QTimer(timeout=play); pt.start(33)
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    app.exec()
    s = live.state
    print(f"ran {time.time()-t0:.0f}s | frames {live.frames} ({live.frames/(time.time()-t0):.0f}/s) attitude updates between maps {live.quicks} | mapper {s.get('ms', 0):.0f} ms per step |"
          f" paint {ov.paint_ms:.1f} ms | rocks shown {len(s.get('rocks', []))} | status '{s.get('status')}' | errors {live.error or s.get('errors')}")
    news.close(); desk.close(); hk.close(); tray.hide(); ov.beat.stop = True; stop.set(); live.stop.set()
    t = time.time()
    while pr.is_alive() and time.time() - t < 12:           # let it save
        try:
            while conn.poll():
                conn.recv()
        except (EOFError, OSError):
            pass
        pr.join(0.1)
    if pr.is_alive():
        pr.terminate()
    live.join(1); src.close(); del buf; live.buf = None
    try:
        shm.close()
    except BufferError:
        pass
    shm.unlink()
    if not args.video:
        halt.unlink(missing_ok=True); session("stop")
    if again:
        lock.close()                                        # else the new one thinks that we still run
    if again and not (again[0] and install(again[0])):
        subprocess.Popen([sys.executable, "-m", "app", *sys.argv[1:]])
    return 0
