from __future__ import annotations

import os
from datetime import datetime

import chess
import chess.pgn

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "partidas")
os.makedirs(OUTPUT_DIR, exist_ok=True)

PIECE_NAMES_PT = {
    chess.PAWN: "Peão",
    chess.KNIGHT: "Cavalo",
    chess.BISHOP: "Bispo",
    chess.ROOK: "Torre",
    chess.QUEEN: "Dama",
    chess.KING: "Rei",
}
PIECE_SYMBOLS = {
    chess.PAWN: "♟",
    chess.KNIGHT: "♞",
    chess.BISHOP: "♝",
    chess.ROOK: "♜",
    chess.QUEEN: "♛",
    chess.KING: "♚",
}


class PGNManager:
    def __init__(self):
        self.game = chess.pgn.Game()
        self.game.headers["Event"] = "Chess Vision Studio"
        self.game.headers["Date"] = datetime.now().strftime("%Y.%m.%d")
        self.game.headers["White"] = "Você"
        self.game.headers["Black"] = "OpenAI"
        self.node = self.game

    def reset(self):
        self.__init__()

    def add_move(self, move: chess.Move):
        self.node = self.node.add_variation(move)

    def save(self) -> str:
        filename = os.path.join(
            OUTPUT_DIR,
            f"partida_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pgn",
        )
        exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=True)
        with open(filename, "w", encoding="utf-8") as file:
            file.write(self.game.accept(exporter))
        return filename


def describe_move(board: chess.Board, move: chess.Move) -> dict:
    piece = board.piece_at(move.from_square)
    if piece is None:
        return {
            "piece": "Peça",
            "piece_type": 0,
            "piece_icon": "♟",
            "color": "pretas" if board.turn == chess.BLACK else "brancas",
            "from": chess.square_name(move.from_square),
            "to": chess.square_name(move.to_square),
            "instruction": f"Mova {chess.square_name(move.from_square)} → {chess.square_name(move.to_square)}",
        }

    piece_name = PIECE_NAMES_PT[piece.piece_type]
    icon = PIECE_SYMBOLS[piece.piece_type]
    from_sq = chess.square_name(move.from_square)
    to_sq = chess.square_name(move.to_square)

    if board.is_castling(move):
        instruction = "Faça o roque pequeno." if to_sq[0] == "g" else "Faça o roque grande."
    elif board.is_capture(move):
        instruction = f"Mova o {piece_name.lower()} de {from_sq} e capture em {to_sq}."
    else:
        instruction = f"Mova o {piece_name.lower()} de {from_sq} para {to_sq}."

    if move.promotion:
        instruction += f" Promova para {PIECE_NAMES_PT[move.promotion].lower()}."

    return {
        "piece": piece_name,
        "piece_type": piece.piece_type,
        "piece_icon": icon,
        "color": "pretas" if piece.color == chess.BLACK else "brancas",
        "from": from_sq,
        "to": to_sq,
        "instruction": instruction,
    }
