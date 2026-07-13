import os
import shutil
import random
import chess
import chess.engine
import chess.pgn

def get_board_presence_map(board):
    """
    Returns a dictionary mapping square names (e.g. 'a1') to 1 (occupied) or 0 (empty).
    """
    presence_map = {}
    for square in chess.SQUARES:
        square_name = chess.square_name(square)
        piece = board.piece_at(square)
        presence_map[square_name] = 1 if piece is not None else 0
    return presence_map

def parse_presence_grid(grid_input):
    """
    Parses various forms of grid input into a dictionary mapping square names to 0 or 1.
    Supported inputs:
    - Multiline string (8 lines, each containing 8 characters of '0' or '1')
    - 1D list of 64 integers/booleans
    - 2D list of 8x8 integers/booleans
    """
    if isinstance(grid_input, str):
        lines = [line.strip() for line in grid_input.strip().split('\n') if line.strip()]
        if len(lines) != 8:
            raise ValueError(f"Multiline string grid must have 8 lines, got {len(lines)}")
        grid = []
        for line in lines:
            if len(line) != 8:
                raise ValueError(f"Each line of string grid must have length 8, got {len(line)}")
            grid.append([int(char) for char in line])
        grid_input = grid
        
    if isinstance(grid_input, list):
        if len(grid_input) == 64:
            square_map = {}
            for sq in range(64):
                square_map[chess.square_name(sq)] = int(grid_input[sq])
            return square_map
        elif len(grid_input) == 8 and all(isinstance(row, list) and len(row) == 8 for row in grid_input):
            square_map = {}
            for r in range(8):
                rank = 8 - r
                for f in range(8):
                    file_char = chr(ord('a') + f)
                    square_name = f"{file_char}{rank}"
                    square_map[square_name] = int(grid_input[r][f])
            return square_map
            
    raise ValueError("Invalid grid input format. Must be a 1D list of 64 elements, a 2D 8x8 list, or an 8-line string.")

def board_to_presence_grid(board, as_string=False):
    """
    Converts a chess.Board into an 8x8 presence grid.
    Row 0 is Rank 8, Row 7 is Rank 1.
    Col 0 is File A, Col 7 is File H.
    """
    grid = []
    for r in range(8):
        rank = 8 - r
        row = []
        for f in range(8):
            square = chess.square(f, rank - 1)
            piece = board.piece_at(square)
            row.append(1 if piece is not None else 0)
        grid.append(row)
        
    if as_string:
        return "\n".join("".join(str(val) for val in row) for row in grid)
    return grid

class ChessGame:
    def __init__(self, fen=None):
        self.board = chess.Board(fen) if fen else chess.Board()
        self.history = [self.board.fen()]

    def get_state(self):
        """
        Returns the current game state details.
        """
        return {
            "fen": self.board.fen(),
            "pgn": str(chess.pgn.Game.from_board(self.board)),
            "turn": "white" if self.board.turn == chess.WHITE else "black",
            "legal_moves": [move.uci() for move in self.board.legal_moves]
        }

    def detect_move_from_presence(self, new_presence_grid):
        """
        Detects which legal move was made by comparing the current board state's
        presence map with the new presence grid.
        """
        new_presence_map = parse_presence_grid(new_presence_grid)
        matching_moves = []
        
        for move in self.board.legal_moves:
            # Simulate the move on a board copy
            board_copy = self.board.copy()
            board_copy.push(move)
            
            # Generate the expected presence after this move
            pred_presence = get_board_presence_map(board_copy)
            
            # Compare maps
            match = True
            for sq_name, val in new_presence_map.items():
                if pred_presence[sq_name] != val:
                    match = False
                    break
            if match:
                matching_moves.append(move)
                
        if not list(matching_moves):
            raise ValueError("No legal move matches the provided presence bitmap.")
        elif len(matching_moves) == 1:
            return matching_moves[0]
        else:
            # Resolve promotions by defaulting to Queen
            promotions = [m for m in matching_moves if m.promotion is not None]
            if promotions:
                queen_prom = [m for m in promotions if m.promotion == chess.QUEEN]
                if queen_prom:
                    return queen_prom[0]
                return promotions[0]
            return matching_moves[0]

    def play_move(self, move):
        """
        Plays a move (accepts chess.Move object or UCI string).
        Updates state and history.
        """
        if isinstance(move, str):
            move = chess.Move.from_uci(move)
            
        if move not in self.board.legal_moves:
            raise ValueError(f"Move {move.uci()} is not legal in current position.")
            
        self.board.push(move)
        self.history.append(self.board.fen())
        return self.board.fen()


class ChessAI:
    def __init__(self, stockfish_path=None):
        self.engine = None
        self.stockfish_path = stockfish_path
        
        # Try to locate Stockfish if no path is given
        if not self.stockfish_path:
            self.stockfish_path = self._find_stockfish()
            
        if self.stockfish_path:
            try:
                self.engine = chess.engine.SimpleEngine.popen_uci(self.stockfish_path)
                print(f"Successfully loaded Stockfish engine from: {self.stockfish_path}")
            except Exception as e:
                print(f"Warning: Failed to load Stockfish at {self.stockfish_path}: {e}")
                print("Falling back to local Minimax AI solver.")
                self.engine = None
        else:
            print("Stockfish not found in standard paths. Falling back to local Minimax AI solver.")

    def _find_stockfish(self):
        # Look in path
        path = shutil.which("stockfish")
        if path:
            return path
        
        # Check standard location guesses
        common_paths = [
            "C:/Program Files/Stockfish/stockfish.exe",
            "C:/Program Files (x86)/Stockfish/stockfish.exe",
            "stockfish.exe",
            "./stockfish.exe"
        ]
        for p in common_paths:
            if os.path.exists(p):
                return p
        return None

    def get_best_move(self, board, limit_time=0.1):
        """
        Retrieves the best move. Uses Stockfish if available, otherwise uses internal Minimax.
        """
        if self.engine:
            try:
                result = self.engine.play(board, chess.engine.Limit(time=limit_time))
                return result.move
            except Exception as e:
                print(f"Error querying Stockfish engine: {e}. Using fallback AI.")
                
        return self._fallback_best_move(board)

    def _fallback_best_move(self, board):
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return None
            
        random.shuffle(legal_moves)
        best_val = -float('inf') if board.turn == chess.WHITE else float('inf')
        best_move = None
        
        depth = 2  # Search depth
        for move in legal_moves:
            board.push(move)
            val = self._minimax(board, depth - 1, -float('inf'), float('inf'), board.turn == chess.WHITE)
            board.pop()
            
            if board.turn == chess.WHITE:
                if val > best_val:
                    best_val = val
                    best_move = move
            else:
                if val < best_val:
                    best_val = val
                    best_move = move
                    
        return best_move

    def _evaluate_board(self, board):
        piece_values = {
            chess.PAWN: 100,
            chess.KNIGHT: 320,
            chess.BISHOP: 330,
            chess.ROOK: 500,
            chess.QUEEN: 900,
            chess.KING: 20000
        }
        val = 0
        for sq in chess.SQUARES:
            piece = board.piece_at(sq)
            if piece is not None:
                piece_val = piece_values[piece.piece_type]
                if piece.color == chess.WHITE:
                    val += piece_val
                else:
                    val -= piece_val
        return val

    def _minimax(self, board, depth, alpha, beta, maximizing_player):
        if depth == 0 or board.is_game_over():
            return self._evaluate_board(board)
            
        if maximizing_player:
            max_eval = -float('inf')
            for move in board.legal_moves:
                board.push(move)
                eval_val = self._minimax(board, depth - 1, alpha, beta, False)
                board.pop()
                max_eval = max(max_eval, eval_val)
                alpha = max(alpha, eval_val)
                if beta <= alpha:
                    break
            return max_eval
        else:
            min_eval = float('inf')
            for move in board.legal_moves:
                board.push(move)
                eval_val = self._minimax(board, depth - 1, alpha, beta, True)
                board.pop()
                min_eval = min(min_eval, eval_val)
                beta = min(beta, eval_val)
                if beta <= alpha:
                    break
            return min_eval

    def close(self):
        if self.engine:
            try:
                self.engine.quit()
            except Exception:
                pass


if __name__ == '__main__':
    print("--- Robot Chess Game & AI Demo (Steps 2 & 3) ---")
    
    # 1. Initialize ChessGame
    game = ChessGame()
    print("\nInitial Board state (White to move):")
    print(game.board)
    print("FEN:", game.board.fen())
    
    # 2. Test Move Detection
    print("\nSimulating detection of a physical move (d2 to d4)...")
    # This matches the presence grid examples in Robot Chess.md
    initial_presence = """
    11111111
    11111111
    00000000
    00000000
    00000000
    00000000
    11111111
    11111111
    """
    
    new_presence = """
    11111111
    11111111
    00000000
    00000000
    00010000
    00000000
    11101111
    11111111
    """
    
    detected_move = game.detect_move_from_presence(new_presence)
    print(f"Detected Move: {detected_move} (UCI: {detected_move.uci()})")
    
    # 3. Apply the move (Gameplay update)
    new_fen = game.play_move(detected_move)
    print("\nBoard state after playing detected move:")
    print(game.board)
    print("New FEN:", new_fen)
    
    # 4. Get stockfish / fallback AI's reply
    print("\nInitializing Chess AI (Stockfish / Minimax Fallback)...")
    ai = ChessAI()
    
    ai_move = ai.get_best_move(game.board)
    print(f"AI Best Move for current FEN: {ai_move}")
    
    if ai_move:
        game.play_move(ai_move)
        print("\nBoard state after AI move:")
        print(game.board)
        print("Final FEN:", game.board.fen())
        
    ai.close()
