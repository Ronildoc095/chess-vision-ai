from __future__ import annotations

import base64
import os
import time
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import chess
import chess.pgn
import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal, Slot

CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "1"))
CAMERA_WIDTH = int(os.getenv("CAMERA_WIDTH", "1280"))
CAMERA_HEIGHT = int(os.getenv("CAMERA_HEIGHT", "720"))
CAMERA_FPS = int(os.getenv("CAMERA_FPS", "30"))

BOARD_SIZE = 800
SQUARE_SIZE = 100
START_FEN = chess.STARTING_FEN

INITIAL_FRAMES = 50
MOTION_HISTORY = 8
SETTLE_FRAMES = 8
SETTLED_FEATURE_FRAMES = 5
MOVE_CONFIRMATIONS = 2
MIN_CHANGE_THRESHOLD = 0.055
MIN_Z_SCORE = 4.0
DEBUG_VISION = os.getenv("DEBUG_VISION", "false").strip().lower() in {"1", "true", "yes", "on"}
MIN_EXPECTED_Z = 1.35
OUTSIDE_PENALTY = 0.45
MOVE_COOLDOWN = 0.8
FRAME_EMIT_FPS = 15
JPEG_QUALITY = 78

FILES = "abcdefgh"
RANKS = "87654321"
SQUARE_NAMES = [f"{f}{r}" for r in RANKS for f in FILES]


def robust_mad(values: np.ndarray, axis=None) -> np.ndarray:
    median = np.median(values, axis=axis)
    return np.median(np.abs(values - median), axis=axis)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def frame_to_data_url(frame: np.ndarray) -> str:
    ok, encoded = cv2.imencode(
        ".jpg",
        frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
    )
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


class BoardProcessor:
    def __init__(self, points: np.ndarray):
        destination = np.float32(
            [
                [0, 0],
                [BOARD_SIZE - 1, 0],
                [BOARD_SIZE - 1, BOARD_SIZE - 1],
                [0, BOARD_SIZE - 1],
            ]
        )
        self.matrix = cv2.getPerspectiveTransform(np.float32(points), destination)

    def warp(self, frame: np.ndarray) -> np.ndarray:
        return cv2.warpPerspective(
            frame,
            self.matrix,
            (BOARD_SIZE, BOARD_SIZE),
            flags=cv2.INTER_LINEAR,
        )

    @staticmethod
    def extract_squares(board: np.ndarray) -> List[np.ndarray]:
        squares = []
        for row in range(8):
            y1, y2 = row * SQUARE_SIZE, (row + 1) * SQUARE_SIZE
            for col in range(8):
                x1, x2 = col * SQUARE_SIZE, (col + 1) * SQUARE_SIZE
                squares.append(board[y1:y2, x1:x2])
        return squares


class FeatureExtractor:
    """Extracts a compact, illumination-tolerant grayscale representation.

    The previous implementation mixed normalized grayscale, gradients and HSV
    histograms. On a fixed webcam this can amplify tiny exposure/white-balance
    changes and create large scores on empty squares.

    Here we keep the signal intentionally simple: a blurred central crop. The
    BoardStateModel then compares two crops using an affine brightness model
    plus structural correlation. This makes a uniform light/exposure change
    much less likely to look like a piece movement.
    """

    def __init__(self):
        self.margin = 16
        self.size = (48, 48)

    def extract_square(self, square: np.ndarray) -> np.ndarray:
        h, w = square.shape[:2]
        m = self.margin
        crop = square[m:h - m, m:w - m]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        gray = cv2.resize(gray, self.size, interpolation=cv2.INTER_AREA)
        return gray.astype(np.float32) / 255.0

    def extract_board(self, board: np.ndarray) -> np.ndarray:
        squares = BoardProcessor.extract_squares(board)
        return np.stack([self.extract_square(s) for s in squares], axis=0)


class BoardStateModel:
    """Learns per-square camera noise and scores structural changes.

    Distance is based on two complementary measures:
      1) brightness-corrected residual between current/reference pixels;
      2) loss of normalized correlation (structure/shape change).

    A square that merely gets brighter/darker therefore stays close to the
    reference. A piece entering/leaving the square changes its structure and
    produces a substantially larger value.
    """

    SCORE_NOISE_FLOOR = 0.0075
    ABSOLUTE_CHANGE_FLOOR = 0.035

    def __init__(self):
        self.baseline: Optional[np.ndarray] = None
        self.noise_median: Optional[np.ndarray] = None
        self.noise_mad: Optional[np.ndarray] = None
        self.ready = False

    @staticmethod
    def square_distance(current: np.ndarray, reference: np.ndarray) -> float:
        x = reference.reshape(-1).astype(np.float32)
        y = current.reshape(-1).astype(np.float32)

        # Robustly remove additive/multiplicative illumination changes.
        x_mean = float(x.mean())
        y_mean = float(y.mean())
        x_std = float(x.std())
        y_std = float(y.std())

        x_center = x - x_mean
        y_center = y - y_mean
        denom = max(x_std * y_std * len(x), 1e-6)
        corr = float(np.dot(x_center, y_center) / denom)
        corr = float(np.clip(corr, -1.0, 1.0))
        correlation_loss = 0.5 * (1.0 - corr)

        # Fit y ~= a*x+b; this explicitly discounts exposure changes.
        var_x = max(float(np.mean(x_center * x_center)), 1e-6)
        a = float(np.mean(x_center * y_center) / var_x)
        b = y_mean - a * x_mean
        predicted = a * x + b
        residual = float(np.mean(np.abs(y - predicted)))
        residual_norm = residual / max(y_std, 0.04)

        # A small structural gradient term helps detect thin pieces/edges while
        # remaining much less sensitive than the old HSV histogram feature.
        gx_r = cv2.Sobel(reference, cv2.CV_32F, 1, 0, ksize=3)
        gy_r = cv2.Sobel(reference, cv2.CV_32F, 0, 1, ksize=3)
        gx_c = cv2.Sobel(current, cv2.CV_32F, 1, 0, ksize=3)
        gy_c = cv2.Sobel(current, cv2.CV_32F, 0, 1, ksize=3)
        mag_r = cv2.magnitude(gx_r, gy_r)
        mag_c = cv2.magnitude(gx_c, gy_c)
        gradient_distance = float(np.mean(np.abs(mag_r - mag_c)))
        gradient_distance /= max(float(np.mean(mag_r)) + float(np.mean(mag_c)), 0.015)

        score = (
            0.55 * float(np.clip(residual_norm, 0.0, 2.0))
            + 0.30 * float(np.clip(correlation_loss, 0.0, 1.0))
            + 0.15 * float(np.clip(gradient_distance, 0.0, 2.0))
        )
        return float(score)

    @classmethod
    def distance_matrix(cls, features: np.ndarray, reference: np.ndarray) -> np.ndarray:
        return np.asarray(
            [
                cls.square_distance(features[i], reference[i])
                for i in range(64)
            ],
            dtype=np.float32,
        )

    def fit(self, feature_frames: np.ndarray):
        self.baseline = np.median(feature_frames, axis=0).astype(np.float32)
        distances = np.stack(
            [self.distance_matrix(frame, self.baseline) for frame in feature_frames],
            axis=0,
        )
        self.noise_median = np.median(distances, axis=0).astype(np.float32)
        self.noise_mad = np.maximum(
            robust_mad(distances, axis=0).astype(np.float32),
            0.001,
        )
        self.ready = True

    def update_after_move(self, settled_features: np.ndarray):
        if self.ready:
            self.baseline = settled_features.astype(np.float32).copy()

    def raw_distances(self, features: np.ndarray) -> np.ndarray:
        return self.distance_matrix(features, self.baseline)

    def scores(self, features: np.ndarray) -> np.ndarray:
        distances = self.raw_distances(features)
        scale = np.maximum(
            1.4826 * self.noise_mad,
            self.SCORE_NOISE_FLOOR,
        )

        # Ignore the normal calibrated noise band. Only what is clearly above
        # that band contributes to the detection score.
        excess = np.maximum(
            distances - (self.noise_median + 4.0 * scale),
            0.0,
        )
        z = excess / scale

        # Absolute floor prevents tiny absolute changes from becoming large
        # merely because a particular square has a very low MAD.
        z = np.where(
            distances >= self.ABSOLUTE_CHANGE_FLOOR,
            z,
            0.0,
        )
        return np.minimum(z, 20.0).astype(np.float32)


class MotionStability:
    def __init__(self):
        self.previous: Optional[np.ndarray] = None
        self.history = deque(maxlen=MOTION_HISTORY)
        self.threshold = 0.015
        self.stable_count = 0
        self.had_motion = False

    @staticmethod
    def normalize_frame(gray: np.ndarray) -> np.ndarray:
        gray = cv2.GaussianBlur(gray, (7, 7), 0)
        gray = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
        gray = gray.astype(np.float32) / 255.0
        mean, std = float(gray.mean()), float(gray.std())
        return (gray - mean) / max(std, 0.05)

    def calibrate_noise(self, gray_frames: List[np.ndarray]):
        scores = []
        prev = None
        for gray in gray_frames:
            cur = self.normalize_frame(gray)
            if prev is not None:
                scores.append(float(np.mean(np.abs(cur - prev))))
            prev = cur
        if not scores:
            self.threshold = 0.02
            return
        arr = np.asarray(scores, dtype=np.float32)
        med, mad = float(np.median(arr)), float(robust_mad(arr))
        self.threshold = clamp(med + 7.0 * max(mad, 0.0005), 0.008, 0.06)

    def update(self, gray: np.ndarray) -> Tuple[float, bool]:
        cur = self.normalize_frame(gray)
        if self.previous is None:
            self.previous = cur
            return 0.0, True
        motion = float(np.mean(np.abs(cur - self.previous)))
        self.previous = cur
        self.history.append(motion)
        recent = float(np.median(self.history))
        moving = recent > self.threshold
        if moving:
            self.stable_count = 0
            self.had_motion = True
        else:
            self.stable_count += 1
        return recent, not moving

    @property
    def settled(self) -> bool:
        return self.stable_count >= SETTLE_FRAMES

    def reset_after_accept(self):
        self.stable_count = 0
        self.had_motion = False


class MoveRecognizer:
    @staticmethod
    def changed_squares_for_move(board: chess.Board, move: chess.Move) -> set:
        changed = {move.from_square, move.to_square}
        if board.is_en_passant(move):
            captured_square = move.to_square - 8 if board.turn == chess.WHITE else move.to_square + 8
            changed.add(captured_square)
        if board.is_castling(move):
            rank = chess.square_rank(move.from_square)
            if chess.square_file(move.to_square) > chess.square_file(move.from_square):
                rook_from, rook_to = chess.square(7, rank), chess.square(5, rank)
            else:
                rook_from, rook_to = chess.square(0, rank), chess.square(3, rank)
            changed.update({rook_from, rook_to})
        return changed

    @staticmethod
    def square_index(square: chess.Square) -> int:
        return (7 - chess.square_rank(square)) * 8 + chess.square_file(square)

    def evaluate(self, board: chess.Board, z_scores: np.ndarray):
        """Rank legal moves using soft visual evidence.

        Visual confidence is intentionally tolerant because webcam images vary
        with perspective, focus and illumination. python-chess remains the hard
        safety gate: only legal moves can ever be returned.
        """
        candidates = []
        for move in board.legal_moves:
            expected_sq = self.changed_squares_for_move(board, move)
            expected_idx = [self.square_index(s) for s in expected_sq]
            expected_scores = np.asarray([z_scores[i] for i in expected_idx], dtype=np.float32)
            min_expected = float(expected_scores.min())
            mean_expected = float(expected_scores.mean())
            max_expected = float(expected_scores.max())

            outside_mask = np.ones(64, dtype=bool)
            outside_mask[expected_idx] = False
            outside = z_scores[outside_mask]
            if outside.size:
                top_k = min(3, outside.size)
                outside_top = np.partition(outside, -top_k)[-top_k:]
                outside_penalty = float(np.mean(outside_top))
            else:
                outside_penalty = 0.0

            score = (
                0.50 * mean_expected
                + 0.30 * max_expected
                + 0.20 * min_expected
                - OUTSIDE_PENALTY * outside_penalty
            )

            if mean_expected >= 1.10 and max_expected >= MIN_EXPECTED_Z:
                candidates.append((move, score))

        if not candidates:
            return None, float("-inf"), []

        candidates.sort(key=lambda x: x[1], reverse=True)
        best_move, best_score = candidates[0]
        return best_move, best_score, candidates[:5]


@dataclass
class RecognitionState:
    candidate_uci: Optional[str] = None
    candidate_count: int = 0
    last_accept_time: float = 0.0


def draw_board_overlay(image: np.ndarray, z_scores: Optional[np.ndarray] = None, candidate_move: Optional[str] = None) -> np.ndarray:
    display = image.copy()
    for i in range(9):
        p = i * SQUARE_SIZE
        cv2.line(display, (p, 0), (p, BOARD_SIZE), (70, 190, 95), 1)
        cv2.line(display, (0, p), (BOARD_SIZE, p), (70, 190, 95), 1)

    if z_scores is not None:
        for idx, score in enumerate(z_scores):
            score = float(score)
            row, col = divmod(idx, 8)
            x, y = col * SQUARE_SIZE, row * SQUARE_SIZE
            if DEBUG_VISION and score >= MIN_Z_SCORE:
                cv2.rectangle(display, (x + 2, y + 2), (x + 98, y + 98), (50, 90, 230), 3)
                cv2.putText(
                    display,
                    f"{score:.1f}",
                    (x + 7, y + 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (0, 235, 255),
                    1,
                    cv2.LINE_AA,
                )

    if candidate_move:
        cv2.rectangle(display, (0, 0), (800, 42), (20, 24, 31), -1)
        cv2.putText(display, f"CANDIDATO  {candidate_move}", (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (235, 245, 250), 2, cv2.LINE_AA)
    return display


class CameraWorker(QObject):
    frame_ready = Signal(str)
    state_changed = Signal(str, str)
    motion_changed = Signal(float, float, bool)
    progress_changed = Signal(int, int)
    candidate_changed = Signal(str)
    move_detected = Signal(str, str, str, str, int, bool)
    move_rejected = Signal(str, str)
    pgn_saved = Signal(str)
    error = Signal(str)
    calibration_ready = Signal()
    stopped = Signal()

    def __init__(self, pgn_manager):
        super().__init__()
        self.cap = None
        self.timer: Optional[QTimer] = None
        self.processor: Optional[BoardProcessor] = None
        self.extractor = FeatureExtractor()
        self.motion = MotionStability()
        self.model = BoardStateModel()
        self.recognizer = MoveRecognizer()
        self.board = chess.Board(START_FEN)
        self.pgn = pgn_manager
        self.recognition = RecognitionState()
        self.initialized = False
        self.initial_feature_buffer: List[np.ndarray] = []
        self.initial_gray_buffer: List[np.ndarray] = []
        self.last_stable_features = deque(maxlen=SETTLED_FEATURE_FRAMES)
        self.running = False
        self.expected_ai_move: Optional[str] = None
        self._last_frame_emit = 0.0

    @Slot()
    def start(self):
        self.cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cap.isOpened():
            self.error.emit(
                f"Não foi possível abrir a câmera {CAMERA_INDEX}. Altere CAMERA_INDEX no .env se necessário."
            )
            return
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.running = True
        self.state_changed.emit("Aguardando calibração", "Selecione os quatro cantos do tabuleiro.")
        self.timer = QTimer()
        self.timer.timeout.connect(self.poll)
        self.timer.start(30)

    @Slot(object)
    def set_calibration(self, points: object):
        if not isinstance(points, (list, tuple)) or len(points) != 4:
            return
        try:
            self.processor = BoardProcessor(np.float32(points))
        except cv2.error as exc:
            self.error.emit(f"Falha na calibração: {exc}")
            return
        self._prepare_learning("Calibrando tabuleiro", "Capturando referência do tabuleiro...")

    def _prepare_learning(self, title: str, detail: str):
        self.initialized = False
        self.initial_feature_buffer.clear()
        self.initial_gray_buffer.clear()
        self.last_stable_features.clear()
        self.motion = MotionStability()
        self.model = BoardStateModel()
        self.recognition = RecognitionState()
        self.state_changed.emit(title, detail)

    @Slot(str)
    def set_expected_ai_move(self, uci: str):
        self.expected_ai_move = uci.strip().lower() or None
        self.recognition = RecognitionState()
        if self.expected_ai_move:
            self.state_changed.emit(
                "Aguardando execução da IA",
                f"Mova fisicamente {self.expected_ai_move} no tabuleiro.",
            )

    @Slot()
    def reset_game(self):
        self.board = chess.Board(START_FEN)
        self.pgn.reset()
        self.expected_ai_move = None
        self._prepare_learning("Nova partida", "Coloque as peças na posição inicial e aguarde...")

    @Slot()
    def save_pgn(self):
        try:
            self.pgn_saved.emit(self.pgn.save())
        except OSError as exc:
            self.error.emit(f"Não foi possível salvar o PGN: {exc}")

    @Slot()
    def stop(self):
        self.running = False
        if self.timer is not None:
            self.timer.stop()
            self.timer.deleteLater()
            self.timer = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.stopped.emit()

    def _emit_frame(self, frame: np.ndarray):
        now = time.monotonic()
        if now - self._last_frame_emit < 1.0 / FRAME_EMIT_FPS:
            return
        self._last_frame_emit = now
        data = frame_to_data_url(frame)
        if data:
            self.frame_ready.emit(data)

    def poll(self):
        if not self.running or self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok:
            self.state_changed.emit("Câmera", "Falha temporária na captura.")
            return

        if self.processor is None:
            self._emit_frame(frame)
            return

        board_image = self.processor.warp(frame)
        gray = cv2.cvtColor(board_image, cv2.COLOR_BGR2GRAY)
        current_features = self.extractor.extract_board(board_image)
        motion_value, stable = self.motion.update(gray)
        self.motion_changed.emit(motion_value, self.motion.threshold, stable)

        if not self.initialized:
            self._capture_initial_model(board_image, current_features, gray)
            self._emit_frame(board_image)
            return

        z_scores = self.model.scores(current_features)

        if not stable:
            self.last_stable_features.clear()
            self.recognition.candidate_uci = None
            self.recognition.candidate_count = 0
            self.candidate_changed.emit("")
            if self.motion.had_motion:
                self.state_changed.emit("Movimento detectado", "Aguardando o tabuleiro estabilizar...")
            self._emit_frame(draw_board_overlay(board_image, z_scores))
            return

        if self.motion.settled:
            settled = self._settled_features(current_features)
            move, status_text = self._recognize_after_settle(settled, z_scores)
            candidate = self.recognition.candidate_uci
            self.candidate_changed.emit(candidate or "")
            self.state_changed.emit(status_text[0], status_text[1])

            if move is not None:
                uci = move.uci()
                if self.expected_ai_move == "__WAITING__":
                    self.state_changed.emit(
                        "IA pensando",
                        "Aguarde a recomendação antes de mover as peças pretas.",
                    )
                    self.recognition = RecognitionState()
                elif self.expected_ai_move and uci != self.expected_ai_move:
                    self.move_rejected.emit(self.expected_ai_move, uci)
                    self.state_changed.emit(
                        "Jogada diferente da sugestão",
                        f"A IA pediu {self.expected_ai_move}, mas a câmera detectou {uci}.",
                    )
                    self.recognition = RecognitionState()
                else:
                    moving_color = self.board.turn
                    move_number = self.board.fullmove_number
                    is_ai_move = self.expected_ai_move is not None
                    san = self.board.san(move)
                    self.board.push(move)
                    self.pgn.add_move(move)
                    self.model.update_after_move(settled)
                    self.motion.reset_after_accept()
                    self.last_stable_features.clear()
                    self.move_detected.emit(
                        uci,
                        san,
                        self.board.fen(),
                        "Brancas" if moving_color == chess.WHITE else "Pretas",
                        move_number,
                        is_ai_move,
                    )
                    self.expected_ai_move = None
                    self.candidate_changed.emit("")
                    self.state_changed.emit("Jogada registrada", f"{san}  •  {uci}")
            self._emit_frame(draw_board_overlay(board_image, z_scores, candidate))
        else:
            self.state_changed.emit("Estabilizando", f"Confirmando imagem {self.motion.stable_count}/{SETTLE_FRAMES}")
            self._emit_frame(draw_board_overlay(board_image, z_scores))

    def _capture_initial_model(self, board_image: np.ndarray, features: np.ndarray, gray: np.ndarray):
        self.initial_feature_buffer.append(features)
        self.initial_gray_buffer.append(gray)
        count = len(self.initial_feature_buffer)
        self.progress_changed.emit(count, INITIAL_FRAMES)
        self.state_changed.emit("Calibrando referência", f"Mantenha tudo parado • {count}/{INITIAL_FRAMES}")
        if count < INITIAL_FRAMES:
            return
        self.model.fit(np.stack(self.initial_feature_buffer, axis=0))
        self.motion.calibrate_noise(self.initial_gray_buffer)
        self.initial_feature_buffer.clear()
        self.initial_gray_buffer.clear()
        self.initialized = True
        self.state_changed.emit("Pronto para jogar", "Faça sua jogada e retire a mão do tabuleiro.")
        self.calibration_ready.emit()

    def _settled_features(self, features: np.ndarray) -> np.ndarray:
        self.last_stable_features.append(features.copy())
        return np.median(np.stack(self.last_stable_features, axis=0), axis=0).astype(np.float32)

    def _recognize_after_settle(self, settled_features: np.ndarray, z_scores: np.ndarray):
        if not self.motion.had_motion:
            return None, ("Aguardando movimento", "O tabuleiro está estável.")

        # In Human vs AI mode, the exact requested move is the strongest prior.
        if self.expected_ai_move and self.expected_ai_move != "__WAITING__":
            try:
                expected = chess.Move.from_uci(self.expected_ai_move)
            except ValueError:
                expected = None
            if expected is not None and expected in self.board.legal_moves:
                expected_idx = [
                    self.recognizer.square_index(s)
                    for s in self.recognizer.changed_squares_for_move(self.board, expected)
                ]
                expected_scores = np.asarray([z_scores[i] for i in expected_idx], dtype=np.float32)
                outside = np.delete(z_scores, expected_idx)
                outside_top = float(np.mean(np.sort(outside)[-3:])) if outside.size else 0.0
                mean_expected = float(expected_scores.mean())
                min_expected = float(expected_scores.min())
                max_expected = float(expected_scores.max())

                if (
                    mean_expected >= 0.75
                    and max_expected >= 1.0
                    and (mean_expected - 0.35 * outside_top) >= 0.45
                ):
                    uci = expected.uci()
                    if self.recognition.candidate_uci == uci:
                        self.recognition.candidate_count += 1
                    else:
                        self.recognition.candidate_uci = uci
                        self.recognition.candidate_count = 1
                    candidate_hint = f"{uci} • confirmação {self.recognition.candidate_count}/{MOVE_CONFIRMATIONS}"
                    if self.recognition.candidate_count >= MOVE_CONFIRMATIONS:
                        now = time.time()
                        if now - self.recognition.last_accept_time >= MOVE_COOLDOWN:
                            self.recognition.last_accept_time = now
                            self.recognition.candidate_uci = None
                            self.recognition.candidate_count = 0
                            return expected, ("Jogada confirmada", candidate_hint)
                    return None, ("Candidato detectado", candidate_hint)

        move, best_score, ranked = self.recognizer.evaluate(self.board, z_scores)
        if move is None:
            top = float(np.max(z_scores)) if z_scores.size else 0.0
            return None, (
                "Aguardando confirmação",
                f"Transição visual detectada, mas ainda insuficiente para identificar o lance (máx. {top:.1f}).",
            )

        uci = move.uci()
        if self.recognition.candidate_uci == uci:
            self.recognition.candidate_count += 1
        else:
            self.recognition.candidate_uci = uci
            self.recognition.candidate_count = 1

        candidate_hint = f"{uci} • confirmação {self.recognition.candidate_count}/{MOVE_CONFIRMATIONS}"
        if self.recognition.candidate_count >= MOVE_CONFIRMATIONS:
            now = time.time()
            if now - self.recognition.last_accept_time >= MOVE_COOLDOWN:
                self.recognition.last_accept_time = now
                self.recognition.candidate_uci = None
                self.recognition.candidate_count = 0
                return move, ("Jogada confirmada", candidate_hint)
        return None, ("Candidato detectado", candidate_hint)

