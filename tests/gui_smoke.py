"""Check automatic X1 observation and disconnect without loading a model or sending commands."""

import time
from argparse import ArgumentParser
from unittest.mock import patch

from PyQt5.QtTest import QTest

from x1_rua.gui import STYLE, W, Window
from x1_rua.l0.device import X1


def wait_for_idle(window):
    deadline = time.monotonic() + 35
    while window.busy:
        assert time.monotonic() < deadline, window.records.toPlainText()
        QTest.qWait(30)


def main():
    ArgumentParser(description=__doc__).parse_args()
    app = W.QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    with (
        patch.object(X1, "begin", side_effect=AssertionError("unexpected control session")) as begin,
        patch.object(X1, "activate", side_effect=AssertionError("unexpected activation")) as activate,
        patch("x1_rua.gui.run", side_effect=AssertionError("unexpected model task")) as run,
    ):
        window = Window(preload=False)
        window.show()
        try:
            wait_for_idle(window)
            assert window.device is not None, window.records.toPlainText()
            assert window.device.live and window.device.robot is None and window.device.lock is None
            assert all(p.pix is not None for p in window.panes.values())
            assert window.held() and window.connect_btn.isEnabled()
            print(window.state.text(), window.hint.text())
            window.connect_btn.click()
            wait_for_idle(window)
            assert window.device is None
            assert all(p.pix is None for p in window.panes.values())
            assert not window.home_btn.isEnabled() and window.held()
            begin.assert_not_called()
            activate.assert_not_called()
            run.assert_not_called()
            print("PASS: read-only startup, three cameras, disconnect")
        finally:
            window.close()
            app.processEvents()


if __name__ == "__main__":
    main()
