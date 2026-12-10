"""Launch the PyQt5 paper-counting test workspace."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description='纸张计数桌面测试工具')
    parser.add_argument('inputs', metavar='图片或文件夹', type=Path, nargs='*')
    args = parser.parse_args(argv)
    try:
        from PyQt5 import QtCore, QtGui, QtWidgets
    except ModuleNotFoundError as error:
        if error.name is None or not error.name.startswith('PyQt5'):
            raise
        print('桌面测试工具需要 PyQt5。可在 pytorch 环境中运行 python -m pip install "PyQt5>=5.15,<6"。',
              file=sys.stderr)
        return 1

    from .theme import STYLE
    from .window import MainWindow

    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling)
    app = QtWidgets.QApplication([sys.argv[0]])
    app.setOrganizationName('PaperCounter')
    app.setApplicationName('Desktop')
    app.setApplicationDisplayName('纸张计数')
    app.setStyle('Fusion')
    if sys.platform == 'win32':
        app.setFont(QtGui.QFont('Microsoft YaHei UI', 9))
    app.setStyleSheet(STYLE)
    window = MainWindow()
    window.show()
    if args.inputs:
        QtCore.QTimer.singleShot(0, lambda: window.add_paths(args.inputs))
    return app.exec_()


if __name__ == '__main__':
    raise SystemExit(main())
