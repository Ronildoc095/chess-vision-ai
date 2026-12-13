from __future__ import annotations

import json
import os
import secrets
from typing import Optional

import chess
from PySide6.QtCore import QObject, QThread, Signal, Slot
from backend.ai import OpenAIChessWorker
from backend.game import describe_move
from backend.vision import CameraWorker


class GameBridge(QObject):
    # Python -> JavaScript
    frameChanged = Signal(str)
    stateChanged = Signal(str, str)
    motionChanged = Signal(float, float, bool)
    progressChanged = Signal(int, int)
    candidateChanged = Signal(str)
    moveDetected = Signal(str)
    aiThinking = Signal()
    aiSuggestion = Signal(str)
    aiError = Signal(str)
    aiConfigured = Signal(bool, str)
    calibrationChanged = Signal(int, str)
    calibrationCompleted = Signal()
    pgnSaved = Signal(str)
    toast = Signal(str, str)
    resetCompleted = Signal()
    stopCameraRequested = Signal()

    # Bridge -> workers
    calibrationSubmitted = Signal(object)
    expectedAIMoveSubmitted = Signal(str)
    resetSubmitted = Signal()
    saveSubmitted = Signal()
    aiRequest = Signal(str, str, object, str)

    def __init__(self, camera_worker: CameraWorker, ai_worker: OpenAIChessWorker):
        super().__init__()
        self.camera_worker = camera_worker
        self.ai_worker = ai_worker
        self.calibration_points: list[tuple[int, int]] = []
        self.current_fen = chess.STARTING_FEN
        self.last_human_fen: Optional[str] = None
        self.ai_request_id = 0
        self.ai_waiting = False

        camera_worker.frame_ready.connect(self._on_frame)
        camera_worker.state_changed.connect(self._on_state)
        camera_worker.motion_changed.connect(self._on_motion)
        camera_worker.progress_changed.connect(self._on_progress)
        camera_worker.candidate_changed.connect(self._on_candidate)
        camera_worker.move_detected.connect(self._on_move)
        camera_worker.move_rejected.connect(self._on_rejected)
        camera_worker.pgn_saved.connect(self.pgnSaved.emit)
        camera_worker.error.connect(self._on_error)
        camera_worker.calibration_ready.connect(self._on_calibration_ready)

        ai_worker.analysis_started.connect(self._on_ai_started)
        ai_worker.move_ready.connect(self._on_ai_ready)
        ai_worker.error.connect(self._on_ai_error)

        self._refresh_ai_status()

    # ---------------------------------------------------------
    # Public JS API
    # ---------------------------------------------------------

    @Slot(float, float)
    def addCalibrationPoint(self, x: float, y: float):
        if len(self.calibration_points) >= 4:
            return
        px, py = int(round(x)), int(round(y))
        self.calibration_points.append((px, py))
        messages = [
            "Ponto 1/4 definido. Clique no canto superior direito.",
            "Ponto 2/4 definido. Clique no canto inferior direito.",
            "Ponto 3/4 definido. Clique no canto inferior esquerdo.",
            "Calibração concluída. Não mexa nas peças.",
        ]
        self.calibrationChanged.emit(len(self.calibration_points), messages[len(self.calibration_points) - 1])
        if len(self.calibration_points) == 4:
            points = list(self.calibration_points)
            self.calibration_points.clear()
            self.calibrationSubmitted.emit(points)

    @Slot()
    def resetCalibration(self):
        self.calibration_points.clear()
        self.calibrationChanged.emit(0, "Clique no canto superior esquerdo.")

    @Slot()
    def newGame(self):
        self.ai_request_id += 1
        self.ai_waiting = False
        self.current_fen = chess.STARTING_FEN
        self.last_human_fen = None
        self.expectedAIMoveSubmitted.emit("")
        self.resetSubmitted.emit()
        self.resetCompleted.emit()
        self.toast.emit("Nova partida", "Coloque as peças na posição inicial.")

    @Slot()
    def savePGN(self):
        self.saveSubmitted.emit()

    @Slot()
    def retryAI(self):
        if not self.current_fen:
            return
        self._request_ai(self.current_fen)

    @Slot()
    def clearAISuggestion(self):
        self.expectedAIMoveSubmitted.emit("")
        self.toast.emit("Sugestão limpa", "A confirmação da jogada da IA foi removida.")

    @Slot(str, str)
    def configureAI(self, api_key: str, model: str):
        key = api_key.strip()
        chosen_model = model.strip() or os.getenv("OPENAI_MODEL", "gpt-5.6-luna")
        if key:
            os.environ["OPENAI_API_KEY"] = key
        os.environ["OPENAI_MODEL"] = chosen_model
        self._refresh_ai_status()
        self.toast.emit("IA configurada", f"Modelo: {chosen_model}")

    @Slot()
    def getAIStatus(self):
        self._refresh_ai_status()

    # ---------------------------------------------------------
    # Camera / game events
    # ---------------------------------------------------------

    def _on_frame(self, frame: str):
        self.frameChanged.emit(frame)

    def _on_state(self, title: str, detail: str):
        self.stateChanged.emit(title, detail)

    def _on_motion(self, value: float, threshold: float, stable: bool):
        self.motionChanged.emit(value, threshold, stable)

    def _on_progress(self, current: int, total: int):
        self.progressChanged.emit(current, total)

    def _on_candidate(self, candidate: str):
        self.candidateChanged.emit(candidate)

    def _on_calibration_ready(self):
        self.calibrationCompleted.emit()
        self.toast.emit("Tabuleiro pronto", "Você joga com as brancas. Faça seu primeiro lance.")

    def _on_rejected(self, expected: str, detected: str):
        self.toast.emit(
            "Jogada não corresponde",
            f"A IA pediu {expected}, mas detectamos {detected}. Ajuste a posição física.",
        )

    def _on_error(self, message: str):
        self.toast.emit("Erro", message)
        self.stateChanged.emit("Erro", message)

    def _on_move(
        self,
        uci: str,
        san: str,
        fen: str,
        side: str,
        move_number: int,
        is_ai: bool,
    ):
        self.current_fen = fen
        board = chess.Board(fen)
        move_payload = {
            "uci": uci,
            "san": san,
            "fen": fen,
            "side": side.lower(),
            "move_number": move_number,
            "is_ai": bool(is_ai),
            "fullmove": board.fullmove_number,
        }
        self.moveDetected.emit(json.dumps(move_payload, ensure_ascii=False))

        if is_ai:
            self.ai_waiting = False
            self.expectedAIMoveSubmitted.emit("")
            self.aiSuggestion.emit(json.dumps({"clear": True}, ensure_ascii=False))
            self.toast.emit("Jogada executada", "Sua vez. Escolha e mova uma peça branca.")
            return

        # Human is always White in this mode.
        if side.lower() == "brancas":
            self.last_human_fen = fen
            self._request_ai(fen)

    # ---------------------------------------------------------
    # OpenAI
    # ---------------------------------------------------------

    def _request_ai(self, fen: str):
        try:
            board = chess.Board(fen)
        except ValueError as exc:
            self._on_ai_error(f"FEN inválido: {exc}")
            return

        legal_uci = [move.uci() for move in board.legal_moves]
        if not legal_uci:
            self.ai_waiting = False
            return

        self.ai_request_id += 1
        request_id = secrets.token_hex(8) + str(self.ai_request_id)
        self.ai_waiting = True
        self.expectedAIMoveSubmitted.emit("__WAITING__")
        self.aiRequest.emit(fen, "pretas", legal_uci, request_id)
        self.aiThinking.emit()

    def _on_ai_started(self):
        self.aiThinking.emit()

    def _on_ai_ready(self, request_id: str, uci: str, san: str, reason: str):
        if not self.ai_waiting:
            return

        # The current position must still be the same position from which the AI started.
        board = chess.Board(self.current_fen)
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            return

        if move not in board.legal_moves:
            return

        info = describe_move(board, move)
        payload = {
            "request_id": request_id,
            "uci": uci,
            "san": san,
            "reason": reason or "A IA analisou a posição e escolheu este lance.",
            **info,
        }
        self.expectedAIMoveSubmitted.emit(uci)
        self.aiSuggestion.emit(json.dumps(payload, ensure_ascii=False))
        self.toast.emit("Jogada da IA", info["instruction"])

    def _on_ai_error(self, message: str):
        self.ai_waiting = False
        self.aiError.emit(message)
        self.toast.emit("IA indisponível", message)

    def _refresh_ai_status(self):
        configured = bool(os.getenv("OPENAI_API_KEY", "").strip())
        model = os.getenv("OPENAI_MODEL", "gpt-5.6-luna")
        self.aiConfigured.emit(configured, model)


def build_threads(camera_worker: CameraWorker, ai_worker: OpenAIChessWorker):
    camera_thread = QThread()
    ai_thread = QThread()
    camera_worker.moveToThread(camera_thread)
    ai_worker.moveToThread(ai_thread)
    return camera_thread, ai_thread
