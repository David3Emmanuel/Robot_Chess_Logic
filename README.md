# Robot Chess

Robot Chess is a physical chess-playing robotic system that integrates computer vision, state tracking, and artificial intelligence to play chess on a physical board using a robotic arm (Yahboom Dofbot). 

This repository contains the software codebase for tracking chess games via camera feeds, calculating best moves using Chess AI, and executing calibration experiments.

---

## Workspace Directory Layout

The repository is organized as follows:

* **`robot_chess/`**: Core python package containing logic and helper functions.
  * **`game.py`**: Handles game logic, legal move calculation, move detection from a binary presence grid, and Chess AI integration (Stockfish/Minimax).
  * **`vision/`**: Vision algorithms for the physical board.
    * **`board_detector.py`**: Calibration script to locate the 7x7 internal corners of an empty chessboard and project the 4 outer corner points.
* **`research/`**: Experimental scripts used during development.
  * **`edge_detector.py`**: Finds board edges using Hough transforms and grouping.
  * **`color_contour.py`**: Board outline fitting via HSV color segmentation.
  * **`panorama_sweep.py`**: Interactive utility to sweep and stitch camera frames.
  * **`legacy/`**: Older corner and line detection experiments.
* **`assets/`**: Calibration images, test photos, and other development media.
  * **`image.png`**: Calibration sample chessboard.
  * **`image_copy.png`**: Second calibration sample chessboard.
* **`play_game.py`**: Interactive console-based game and occupancy simulation loop.

---

## Installation & Setup

This project uses [uv](https://github.com/astral-sh/uv) for fast, robust package management.

### Prerequisites

* Python >= 3.13
* A webcam or connected camera (for real-world visual testing)

### Installation

To set up the virtual environment and install dependencies:

```bash
# Install dependencies and create a virtual environment
uv sync
```

This will automatically create a `.venv` directory and install the required dependencies (such as `opencv-python` and `python-chess`).

---

## Running the Simulation

You can simulate playing a game on the system by running the main play loop:

```bash
# Run the interactive play loop
uv run play_game.py
```

### Simulation Commands
Inside the loop, you can:
1. Simulating moves: Enter standard start and end squares (e.g., `e2 e4`). The terminal will generate a simulated 8x8 presence bitmap, feed it through the move detection algorithm, verify its legality, and update the game.
2. Direct presence entry: Type `bitmap` to manually paste an 8x8 matrix (zeros and ones) representing piece presence, simulating a raw input from the camera.
3. Quit: Type `exit` to end the game and view the final game notation (PGN).

---

## System Architecture

The robot chess pipeline runs in three main phases:

```
[Camera Feed] ➔ [Computer Vision] ➔ [Game & AI Logic] ➔ [Robot Execution]
```

1. **Computer Vision (WIP)**: 
   Processes live frames from the camera. Calibrates using `robot_chess/vision/board_detector.py` to identify the chessboard corners, warp the perspective to a flat 2D layout, and segment it into 64 squares to detect piece occupancy (presence bitmap).
2. **Game State & AI Logic (`robot_chess/game.py`)**: 
   Stores game history and detects chess moves by comparing live occupancy changes against the list of legal moves. It then queries Chess AI (Stockfish or custom Minimax fallback) to generate the optimal response.
3. **Robot Arm Control (Future)**: 
   Converts the coordinates of the chosen move into coordinate waypoints, executes inverse kinematics, and sends servo commands to the robotic arm to make the physical move.
