import sys
import chess
from robot_chess.game import ChessGame, board_to_presence_grid, parse_presence_grid

def print_presence_map_formatted(presence_map_or_str):
    """
    Cleaner layout for displaying the presence board layout in the terminal.
    """
    if isinstance(presence_map_or_str, str):
        grid_str = presence_map_or_str
    else:
        grid_str = board_to_presence_grid(presence_map_or_str, as_string=True)
    
    print("   a b c d e f g h")
    print("   ---------------")
    for idx, line in enumerate(grid_str.split('\n')):
        rank = 8 - idx
        print(f"{rank} | {' '.join(line)}")

def main():
    print("==================================================")
    print("           ROBOT CHESS: HUMAN PLAY LOOP           ")
    print("==================================================")
    print("This script simulates playing a 2-player chess game")
    print("where moves are detected purely from a presence bitmap.")
    print("You can simulate moves by typing standard square coordinates,")
    print("or paste a raw 8x8 presence bitmap block directly.")
    print("==================================================\n")
    
    game = ChessGame()
    
    while not game.board.is_game_over():
        print(f"\n--- Turn: {game.board.turn == chess.WHITE and 'WHITE' or 'BLACK'} ---")
        print("\n[Current Board Position]")
        print(game.board)
        
        # Get the presence bitmap for the current board
        curr_presence_str = board_to_presence_grid(game.board, as_string=True)
        print("\n[Current Presence Bitmap]")
        print_presence_map_formatted(curr_presence_str)
        
        print("\nOptions:")
        print("1. Simulate a move by typing: '<from_square> <to_square>' (e.g., 'e2 e4')")
        print("2. Input a raw 8x8 presence bitmap (type 'bitmap' to start pasting)")
        print("3. Quit (type 'exit')")
        
        choice = input("\nYour choice/move: ").strip().lower()
        
        if choice == 'exit':
            print("Exiting game.")
            sys.exit(0)
            
        elif choice == 'bitmap':
            print("\nEnter/paste your 8x8 presence bitmap (8 lines, each with 8 characters of 0 or 1):")
            bitmap_lines = []
            for i in range(8):
                line = input(f"Row {8-i}: ").strip()
                # Strip spaces or commas to make it flexible for manual inputs
                line = line.replace(" ", "").replace(",", "")
                bitmap_lines.append(line)
            
            new_presence_str = "\n".join(bitmap_lines)
            try:
                # Detect the move based on the pasted presence bitmap
                detected_move = game.detect_move_from_presence(new_presence_str)
                print(f"\n>>> Success! Detected move: {detected_move} (UCI: {detected_move.uci()})")
                game.play_move(detected_move)
            except Exception as e:
                print(f"\n>>> Error parsing presence bitmap or detecting move: {e}")
                
        else:
            # Try to parse it as a simulated move (e.g., 'e2 e4')
            parts = choice.split()
            if len(parts) == 2:
                from_sq, to_sq = parts[0], parts[1]
                try:
                    # Create a temporary board copy, play the move, and generate the new presence bitmap
                    move_to_simulate = chess.Move.from_uci(f"{from_sq}{to_sq}")
                    # Support promotions if it's a promotion move (pawn to 8th/1st rank)
                    if move_to_simulate not in game.board.legal_moves:
                        pawn = game.board.piece_at(chess.parse_square(from_sq))
                        if pawn and pawn.piece_type == chess.PAWN:
                            if (game.board.turn == chess.WHITE and to_sq[1] == '8') or (game.board.turn == chess.BLACK and to_sq[1] == '1'):
                                # Default to Queen promotion for simulation
                                move_to_simulate = chess.Move.from_uci(f"{from_sq}{to_sq}q")
                    
                    if move_to_simulate not in game.board.legal_moves:
                        print(f"\n>>> Move {from_sq} to {to_sq} is not legal in the current position.")
                        continue
                        
                    sim_board = game.board.copy()
                    sim_board.push(move_to_simulate)
                    
                    # Generate the simulated presence bitmap
                    simulated_presence = board_to_presence_grid(sim_board, as_string=True)
                    print("\n[Simulated Camera Presence Bitmap]")
                    print_presence_map_formatted(simulated_presence)
                    
                    # Pass the presence bitmap to our detection module
                    detected_move = game.detect_move_from_presence(simulated_presence)
                    print(f"\n>>> Detected Move from bitmap: {detected_move} (UCI: {detected_move.uci()})")
                    
                    # Play the move
                    game.play_move(detected_move)
                except Exception as e:
                    print(f"\n>>> Invalid coordinates or move simulation error: {e}")
            else:
                print("\n>>> Invalid input. Please type a move (e.g., 'e2 e4') or 'bitmap' or 'exit'.")
                
    print("\n========================= GAME OVER =========================")
    print(f"Result: {game.board.result()}")
    print("Final PGN:")
    print(game.get_state()["pgn"])

if __name__ == '__main__':
    main()
