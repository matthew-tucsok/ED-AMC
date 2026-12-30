# Third-party software

The ED-AMC installer includes the software below. Each part stays under its own licence, and the ED-AMC licence does not apply to it. After installation, the licence texts are in `python\LICENSE.txt` and in the folders of the packages in `python\Lib\site-packages`.

| Software | Licence |
|---|---|
| Python | PSF License |
| Qt and PySide6 (`PySide6_Essentials`, `shiboken6`) | LGPL 3.0 |
| NumPy, SciPy, Numba, Protocol Buffers | BSD |
| llvmlite | BSD, Apache 2.0 with LLVM exception |
| OpenCV, FlatBuffers | Apache 2.0 |
| packaging | Apache 2.0 or BSD |
| ONNX Runtime, DXcam, comtypes, PyWinRT | MIT |
| typing_extensions | PSF License |

## Qt and PySide6

ED-AMC uses Qt and PySide6, © The Qt Company Ltd. and other contributors, under the GNU Lesser General Public License, version 3: [LGPL-3.0.txt](licenses/LGPL-3.0.txt), which builds on [GPL-3.0.txt](licenses/GPL-3.0.txt).

They are unmodified and installed as separate files in `python\Lib\site-packages\PySide6` and `python\Lib\site-packages\shiboken6`. You may replace them with your own modified versions. Nothing in the ED-AMC licence restricts this, or reverse engineering to debug such changes.

The versions are listed in [requirements-lock.txt](https://github.com/matthew-tucsok/ED-AMC/blob/main/packaging/requirements-lock.txt). Source code: [PySide6](https://code.qt.io/cgit/pyside/pyside-setup.git/), [Qt](https://download.qt.io/official_releases/qt/).
