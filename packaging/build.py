"""Builds what players install: this program, its own Python and every package, in one folder, and an installer around it.

    python packaging/build.py             build/ED-AMC (the folder) and, where Inno Setup 6 is installed, build/ED-AMC-setup-<version>.exe
    python packaging/build.py --lock      write requirements-lock.txt anew from the versions in this Python (run it with .venv after updating and testing)

Needs Python 3.12 on 64-bit Windows and internet. Everything fetched has a checksum in this folder."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT, OUT, LOCK = HERE.parent, HERE.parent / "build", HERE / "requirements-lock.txt"
PYTHON = "https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip", "4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3"      # the last 3.12 that python.org builds for Windows
TESTS = {"colorama", "iniconfig", "packaging", "pluggy", "pygments", "pytest"}
OURS = "app", "edmapper", "docs", "README.md", "LICENSE", "THIRD-PARTY.md", "licenses"
# parts of packages that ED-AMC never loads
SPARE = ("sympy*", "mpmath*", "isympy*", "bin", "share", "Scripts", "PySide6/qml", "PySide6/translations", "PySide6/resources", "PySide6/metatypes", "PySide6/typesystems", "PySide6/include", "PySide6/glue", "PySide6/support",
         "PySide6/*.exe", "PySide6/*.pyi", "PySide6/*.lib", "PySide6/opengl32sw.dll", "PySide6/Qt6Quick*", "PySide6/Qt6Qml*", "PySide6/Qt6Designer*", "PySide6/Qt6Labs*", "PySide6/QtQuick*", "PySide6/QtQml*", "PySide6/QtDesigner*",
         "PySide6/plugins/designer", "PySide6/plugins/qmltooling", "PySide6/plugins/sqldrivers", "cv2/opencv_videoio_ffmpeg*",
         "scipy/**/tests", "numpy/**/tests", "numba/tests", "onnxruntime/tools", "onnxruntime/transformers", "onnxruntime/quantization")


def run(*a, **k):
    print(">", *a, flush=True); subprocess.run([str(x) for x in a], check=True, **k)


def lock():
    pins = [x for x in subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).split() if x.split("==")[0].lower() not in TESTS]
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "pins.txt").write_text("\n".join(pins))
        run(sys.executable, "-m", "pip", "install", "--quiet", "--dry-run", "--ignore-installed", "--only-binary", ":all:", "--report", Path(d) / "r.json", "-r", Path(d) / "pins.txt")
        L = sorted((i["metadata"]["name"], i["metadata"]["version"], i["download_info"]["archive_info"]["hashes"]["sha256"]) for i in json.loads((Path(d) / "r.json").read_text(encoding="utf-8"))["install"])
    LOCK.write_text("# What the installer brings along, for 64-bit Windows and Python 3.12. pip compares the checksums. Made by build.py --lock.\n"
                    + "".join(f"{n}=={v} --hash=sha256:{h}\n" for n, v, h in L), encoding="utf-8", newline="\n")
    print(len(L), "packages")


def folder(to):
    if to.exists():
        shutil.rmtree(to)
    py = to / "python"; site = py / "Lib" / "site-packages"; site.mkdir(parents=True)
    z = OUT / PYTHON[0].rsplit("/", 1)[1]
    if not z.exists():
        urllib.request.urlretrieve(PYTHON[0], z)
    if hashlib.sha256(z.read_bytes()).hexdigest() != PYTHON[1]:
        z.unlink(); raise SystemExit("Python arrived with a wrong checksum")
    with zipfile.ZipFile(z) as f:
        f.extractall(py)
    # With this file Python looks for modules in these places only, whatever else is installed on the PC
    (py / "python312._pth").write_text("python312.zip\n.\nLib\\site-packages\n..\n")
    run(sys.executable, "-m", "pip", "install", "--no-deps", "--require-hashes", "--only-binary", ":all:", "--no-compile", "--disable-pip-version-check", "--target", site, "-r", LOCK)
    for s in SPARE:
        for p in list(site.glob(s)):
            shutil.rmtree(p) if p.is_dir() else p.unlink(missing_ok=True)
    if not list((site / "onnxruntime").glob("LICENSE*")):
        raise SystemExit("onnxruntime came without its licence text, which has to be passed on")
    for p in (site / "PySide6").glob("msvcp140*.dll"):   # onnxruntime wants them too, and not every PC has them
        shutil.copy2(p, py)
    # only what is committed: nothing private that lies around can slip in
    for f in subprocess.check_output(["git", "ls-files", "-z", *OURS], cwd=ROOT, text=True).split("\0"):
        if f:
            (to / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT / f, to / f)
    shutil.copy2(HERE / "ED-AMC.ico", to)


CHECK = """
import sys, os
assert all(p.lower().startswith(os.getcwd().lower()) for p in sys.path), sys.path
import numba, scipy.optimize, scipy.spatial, cv2, dxcam, comtypes, onnxruntime
from PySide6 import QtOpenGL, QtWidgets, QtSvg
import app.main, app.overlay, app.worker, app.atlas, app.capture, app.news, app.update, edmapper.engine, edmapper.link
from edmapper import rocks, hud, segnet, warm
a = QtWidgets.QApplication([]); hud.RangeNet(); warm.up()
import ssl, urllib.request; ssl.create_default_context()
print("the folder works:", len(sys.modules), "modules,", onnxruntime.get_available_providers())
"""


def check(to):
    """Does it run with nothing but itself? On a copy, so that no compiled leftovers get into the installer."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        c = Path(d) / "with space ä"; shutil.copytree(to, c)
        e = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PYTHON", "VIRTUAL_ENV"))}
        root = os.environ["SystemRoot"]
        run(c / "python" / "python.exe", "-c", CHECK, cwd=c, env=dict(e, PATH=rf"{root}\System32;{root}", QT_QPA_PLATFORM="offscreen", EDAMC_HOME=str(Path(d) / "home")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--lock", action="store_true"); ap.add_argument("--no-installer", action="store_true"); a = ap.parse_args()
    if a.lock:
        return lock()
    if sys.version_info[:2] != (3, 12) or sys.maxsize < 2 ** 32:
        raise SystemExit("needs 64-bit Python 3.12")
    version = next(x.split('"')[1] for x in (ROOT / "edmapper" / "__init__.py").read_text(encoding="utf-8").splitlines() if x.startswith("VERSION"))
    OUT.mkdir(exist_ok=True); to = OUT / "ED-AMC"
    folder(to); check(to)
    print(f"{to}: {sum(f.stat().st_size for f in to.rglob('*') if f.is_file()) / 1e6:.0f} MB")
    if a.no_installer:
        return
    iscc = shutil.which("ISCC") or next((str(p) for p in (Path(os.environ.get(v, "C:/")) / "Inno Setup 6/ISCC.exe" for v in ("ProgramFiles(x86)", "ProgramFiles")) if p.exists()), None)
    if iscc is None:
        raise SystemExit("The folder is ready. For the installer, Inno Setup 6 has to be installed (jrsoftware.org).")
    run(iscc, "/Q", f"/DVersion={version}", HERE / "ED-AMC.iss")
    f = OUT / f"ED-AMC-setup-{version}.exe"
    s = hashlib.sha256(f.read_bytes()).hexdigest(); (OUT / (f.name + ".sha256")).write_text(f"{s}  {f.name}\n")
    print(f"{f}: {f.stat().st_size / 1e6:.0f} MB, sha256 {s}")


if __name__ == "__main__":
    main()
