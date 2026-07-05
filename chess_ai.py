"""
Chess AI using Minimax with Alpha-Beta Pruning
================================================

Requires the `python-chess` library for board representation and legal
move generation (this lets the AI focus on search/evaluation logic
rather than reimplementing chess rules):

    pip install chess

Run this file directly to play a game against the AI from the terminal.
"""

import time

import chess

# ---------------------------------------------------------------------------
# Piece values and piece-square tables (standard, White's perspective).
# For Black, tables are mirrored (flipped vertically) when scoring.
# ---------------------------------------------------------------------------

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,  # handled separately (king safety not material)
}

PAWN_TABLE = [
     0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
     5,  5, 10, 25, 25, 10,  5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5, -5,-10,  0,  0,-10, -5,  5,
     5, 10, 10,-20,-20, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0,
]

KNIGHT_TABLE = [
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
]

BISHOP_TABLE = [
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
]

ROOK_TABLE = [
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10, 10, 10, 10, 10,  5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     0,  0,  0,  5,  5,  0,  0,  0,
]

QUEEN_TABLE = [
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
     -5,  0,  5,  5,  5,  5,  0, -5,
      0,  0,  5,  5,  5,  5,  0, -5,
    -10,  5,  5,  5,  5,  5,  0,-10,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20,
]

KING_TABLE_MIDDLEGAME = [
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
     20, 20,  0,  0,  0,  0, 20, 20,
     20, 30, 10,  0,  0, 10, 30, 20,
]

PIECE_TABLES = {
    chess.PAWN: PAWN_TABLE,
    chess.KNIGHT: KNIGHT_TABLE,
    chess.BISHOP: BISHOP_TABLE,
    chess.ROOK: ROOK_TABLE,
    chess.QUEEN: QUEEN_TABLE,
    chess.KING: KING_TABLE_MIDDLEGAME,
}


def evaluate_board(board: chess.Board) -> int:
    """
    Static evaluation of a position from White's perspective.
    Positive scores favor White, negative favor Black.

    Combines material value with piece-square table bonuses that
    encourage sensible piece placement (knights toward the center,
    king toward safety, etc).
    """
    if board.is_checkmate():
        # The side to move is in checkmate -> very bad for them.
        return -99999 if board.turn == chess.WHITE else 99999

    if board.is_stalemate() or board.is_insufficient_material() or \
       board.is_seventyfive_moves() or board.is_fivefold_repetition():
        return 0

    score = 0
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is None:
            continue

        value = PIECE_VALUES[piece.piece_type]
        table = PIECE_TABLES[piece.piece_type]

        if piece.color == chess.WHITE:
            # Table is defined from White's viewpoint, rank 0 = rank 1 (a1..h1)
            # chess.SQUARES index 0 is a1, so we need to flip vertically for
            # standard PST orientation (index 0 in table = rank 8 typically).
            score += value + table[chess.square_mirror(square)]
        else:
            score -= value + table[square]

    return score


def order_moves(board: chess.Board, moves):
    """
    Simple move ordering heuristic to improve alpha-beta pruning efficiency:
    captures (especially high-value-victim/low-value-attacker) and checks
    are searched first, since they are more likely to cause cutoffs.
    """
    def move_score(move):
        score = 0
        if board.is_capture(move):
            victim = board.piece_at(move.to_square)
            attacker = board.piece_at(move.from_square)
            victim_value = PIECE_VALUES[victim.piece_type] if victim else 0
            attacker_value = PIECE_VALUES[attacker.piece_type] if attacker else 0
            score += 10 * victim_value - attacker_value
        if board.gives_check(move):
            score += 50
        if move.promotion:
            score += PIECE_VALUES.get(move.promotion, 0)
        return score

    return sorted(moves, key=move_score, reverse=True)


def minimax(board: chess.Board, depth: int, alpha: float, beta: float,
            maximizing_player: bool, nodes_counter=None):
    """
    Minimax search with alpha-beta pruning.

    Args:
        board: current chess.Board state (mutated in place via push/pop)
        depth: remaining plies to search
        alpha: best score maximizer can guarantee so far
        beta: best score minimizer can guarantee so far
        maximizing_player: True if the current node is a maximizing node
                            (i.e. it's White's move being scored best-case)
        nodes_counter: optional list[int] used to count nodes visited

    Returns:
        (score, best_move) tuple. best_move is None at leaf nodes.
    """
    if nodes_counter is not None:
        nodes_counter[0] += 1

    if depth == 0 or board.is_game_over():
        return evaluate_board(board), None

    legal_moves = order_moves(board, list(board.legal_moves))
    best_move = None

    if maximizing_player:
        max_eval = float('-inf')
        for move in legal_moves:
            board.push(move)
            eval_score, _ = minimax(board, depth - 1, alpha, beta, False, nodes_counter)
            board.pop()

            if eval_score > max_eval:
                max_eval = eval_score
                best_move = move

            alpha = max(alpha, eval_score)
            if beta <= alpha:
                break  # beta cutoff: minimizer will avoid this branch

        return max_eval, best_move

    else:
        min_eval = float('inf')
        for move in legal_moves:
            board.push(move)
            eval_score, _ = minimax(board, depth - 1, alpha, beta, True, nodes_counter)
            board.pop()

            if eval_score < min_eval:
                min_eval = eval_score
                best_move = move

            beta = min(beta, eval_score)
            if beta <= alpha:
                break  # alpha cutoff: maximizer will avoid this branch

        return min_eval, best_move


def find_best_move(board: chess.Board, depth: int, verbose: bool = True):
    """
    Top-level search entry point. Returns the best move for the side to
    move at the given board position, searching `depth` plies ahead.
    """
    maximizing = board.turn == chess.WHITE
    nodes = [0]
    start = time.time()

    score, best_move = minimax(
        board, depth,
        alpha=float('-inf'), beta=float('inf'),
        maximizing_player=maximizing,
        nodes_counter=nodes,
    )

    elapsed = time.time() - start
    if verbose:
        print(f"  [depth={depth}] evaluated {nodes[0]} nodes in {elapsed:.2f}s "
              f"-> score={score}, move={board.san(best_move) if best_move else None}")

    return best_move


# ---------------------------------------------------------------------------
# Simple command-line interface to play against the AI
# ---------------------------------------------------------------------------

def play_terminal_game(ai_depth: int = 3, human_color: bool = chess.WHITE):
    """
    Play a game in the terminal. The human enters moves in UCI format
    (e.g. 'e2e4') or SAN format (e.g. 'Nf3'). The AI plays the other side.
    """
    board = chess.Board()

    print("Chess vs Minimax AI (alpha-beta pruning)")
    print(f"You are playing {'White' if human_color == chess.WHITE else 'Black'}.")
    print("Enter moves in UCI (e2e4) or SAN (Nf3) notation. Type 'quit' to exit.\n")

    while not board.is_game_over():
        print(board)
        print()

        if board.turn == human_color:
            move_str = input("Your move: ").strip()
            if move_str.lower() in ("quit", "exit"):
                print("Goodbye!")
                return
            try:
                move = board.parse_san(move_str)
            except ValueError:
                try:
                    move = chess.Move.from_uci(move_str)
                    if move not in board.legal_moves:
                        raise ValueError
                except ValueError:
                    print("Invalid move, try again.\n")
                    continue
            board.push(move)
        else:
            print("AI is thinking...")
            move = find_best_move(board, ai_depth)
            print(f"AI plays: {board.san(move)}\n")
            board.push(move)

    print(board)
    print("\nGame over:", board.result())
    outcome = board.outcome()
    if outcome:
        print("Reason:", outcome.termination.name)


if __name__ == "__main__":
    # Example 1: Have the AI pick a move for the starting position.
    # board = chess.Board()
    # best = find_best_move(board, depth=3)
    # print("Best move:", best)

    # Example 2: Play an interactive game against the AI in the terminal.
    play_terminal_game(ai_depth=3, human_color=chess.WHITE)
