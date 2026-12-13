from __future__ import annotations

import json
import os
from typing import Optional

import chess
from PySide6.QtCore import QObject, Signal, Slot

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.6-luna")
AI_MAX_RETRIES = 2


class OpenAIChessWorker(QObject):
    analysis_started = Signal()
    move_ready = Signal(str, str, str, str)
    error = Signal(str)

    @Slot(str, str, object, str)
    def analyze(self, fen: str, color_name: str, legal_moves: object, request_id: str):
        self.analysis_started.emit()

        if OpenAI is None:
            self.error.emit("O pacote openai não está instalado.")
            return

        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            self.error.emit("OPENAI_API_KEY não configurada.")
            return

        try:
            client = OpenAI(api_key=api_key)
            board = chess.Board(fen)
            legal_uci = [str(x) for x in legal_moves]
            if not legal_uci:
                self.error.emit("A posição não possui movimentos legais.")
                return

            model = os.getenv("OPENAI_MODEL", DEFAULT_MODEL)
            prompt = self._build_prompt(board, color_name, legal_uci)
            last_error = ""

            for attempt in range(AI_MAX_RETRIES):
                try:
                    response = client.responses.create(
                        model=model,
                        instructions=(
                            "Você é o jogador de xadrez de uma aplicação desktop. "
                            "Escolha uma única jogada legal. Analise material, segurança do rei, "
                            "tática, desenvolvimento e posição. Você DEVE escolher somente uma jogada "
                            "da lista legal_uci. Responda somente JSON válido, sem markdown. "
                            'Formato: {"move":"e7e5","reason":"explicação curta em português"}'
                        ),
                        input=prompt,
                    )
                    data = self._parse_json((response.output_text or "").strip())
                    move_uci = str(data.get("move", "")).strip().lower()
                    reason = str(data.get("reason", "")).strip()
                    normalized = self._normalize_move(move_uci, board, legal_uci)
                    if normalized is None:
                        raise ValueError(f"Movimento inválido retornado: {move_uci!r}")
                    move = chess.Move.from_uci(normalized)
                    san = board.san(move)
                    self.move_ready.emit(request_id, normalized, san, reason[:700])
                    return
                except Exception as exc:
                    last_error = str(exc)
                    prompt = self._retry_prompt(board, legal_uci, last_error)

            self.error.emit(f"Não foi possível obter uma jogada válida da IA: {last_error}")
        except Exception as exc:
            self.error.emit(f"Erro na OpenAI: {exc}")

    @staticmethod
    def _build_prompt(board: chess.Board, color_name: str, legal_uci: list[str]) -> str:
        return (
            f"Você joga com as {color_name}.\n"
            f"FEN: {board.fen()}\n"
            f"Lista completa de movimentos legais em UCI:\n{', '.join(legal_uci)}\n\n"
            "Escolha apenas UMA opção. Justifique em no máximo duas frases."
        )

    @staticmethod
    def _retry_prompt(board: chess.Board, legal_uci: list[str], error: str) -> str:
        return (
            "O retorno anterior falhou. Tente novamente.\n"
            f"Erro: {error}\n"
            f"FEN: {board.fen()}\n"
            f"Você DEVE escolher exatamente uma destas jogadas:\n{', '.join(legal_uci)}\n"
            'Formato obrigatório: {"move":"<uci>","reason":"<curto>"}'
        )

    @staticmethod
    def _parse_json(raw: str) -> dict:
        if not raw:
            raise ValueError("Resposta vazia da IA")
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            start, end = raw.find("{"), raw.rfind("}")
            if start >= 0 and end > start:
                return json.loads(raw[start:end + 1])
            raise ValueError("A resposta não contém JSON válido")

    @staticmethod
    def _normalize_move(value: str, board: chess.Board, legal_uci: list[str]) -> Optional[str]:
        if value in legal_uci:
            return value
        for uci in legal_uci:
            move = chess.Move.from_uci(uci)
            if board.san(move).lower() == value:
                return uci
        return None
