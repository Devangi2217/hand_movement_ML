# Hand Movement Particle Tracker

## Overview
This project uses a live camera feed to track hand movements in real time and
renders a particle system that follows the hand path. The particles move with
hand gestures to create a smooth, responsive visualization of motion.

## Key Features
- Real-time hand tracking from a webcam
- Particle trail that follows hand motion
- Motion smoothing to reduce jitter
- Configurable particle count and speed

## Tech Stack
- Python
- OpenCV
- MediaPipe
- NumPy
- Gradio (web demo)

## Local Demo (Webcam GUI)
1. Install local dependencies:
   ```
   pip install -r requirements-local.txt
   ```
2. Run the app:
   ```
   python hand_particles.py
   ```
3. Allow camera access and move your hand. Press `q` to quit.

## Web Demo (Gradio / Hugging Face Spaces)
1. Requirements for Spaces:
   ```
   pip install -r requirements.txt
   ```
2. Run locally:
   ```
   python app.py
   ```
3. Deploy by pushing this repo to a Hugging Face Space.

## Notes
- Works best with good lighting.
- If the camera does not open, close other apps that may be using it.
