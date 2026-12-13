from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the project root regardless of the working directory.
ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

from PySide6.QtCore import QUrl, QThread, Qt
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineCore import QWebEnginePage
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QApplication, QMainWindow

from backend.ai import OpenAIChessWorker
from backend.game import PGNManager
from backend.vision import CameraWorker
from bridge import GameBridge


class DebugPage(QWebEnginePage):
    def javaScriptConsoleMessage(self, level, message, line, source):
        print(f"[WEB] {source}:{line} :: {message}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Chess Vision Studio — Human vs AI")
        self.resize(1500, 940)
        self.setMinimumSize(1150, 760)

        self.pgn_manager = PGNManager()
        self.camera_worker = CameraWorker(self.pgn_manager)
        self.ai_worker = OpenAIChessWorker()

        self.camera_thread = QThread(self)
        self.ai_thread = QThread(self)
        self.camera_worker.moveToThread(self.camera_thread)
        self.ai_worker.moveToThread(self.ai_thread)

        self.bridge = GameBridge(self.camera_worker, self.ai_worker)
        self.channel = QWebChannel(self)
        self.channel.registerObject("bridge", self.bridge)

        self.web = QWebEngineView(self)
        self.web.setPage(DebugPage(self.web))
        self.web.page().setWebChannel(self.channel)
        self.setCentralWidget(self.web)

        self.camera_thread.started.connect(self.camera_worker.start)
        self.bridge.calibrationSubmitted.connect(self.camera_worker.set_calibration)
        self.bridge.expectedAIMoveSubmitted.connect(self.camera_worker.set_expected_ai_move)
        self.bridge.resetSubmitted.connect(self.camera_worker.reset_game)
        self.bridge.saveSubmitted.connect(self.camera_worker.save_pgn)
        self.bridge.stopCameraRequested.connect(self.camera_worker.stop)
        self.camera_worker.stopped.connect(self.camera_thread.quit)
        self.bridge.aiRequest.connect(self.ai_worker.analyze)

        self.camera_thread.start()
        self.ai_thread.start()

        html = ROOT / "frontend" / "index.html"
        self.web.setUrl(QUrl.fromLocalFile(str(html)))

    def closeEvent(self, event):
        # QTimer belongs to the camera worker thread; request the stop through
        # a queued signal instead of calling the worker directly from the GUI thread.
        self.bridge.stopCameraRequested.emit()
        self.camera_thread.quit()
        self.camera_thread.wait(4000)
        self.ai_thread.quit()
        self.ai_thread.wait(4000)
        event.accept()


def main():
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    app = QApplication(sys.argv)
    app.setApplicationName("Chess Vision Studio")
    app.setApplicationDisplayName("Chess Vision Studio")
    app.setOrganizationName("Chess Vision Studio")

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
