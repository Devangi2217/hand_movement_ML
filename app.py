import os
import random

# Force CPU execution to avoid GPU/GL issues on Spaces.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["MEDIAPIPE_DISABLE_GPU"] = "1"

import cv2
import gradio as gr
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

SPAWN_PER_FRAME = 3
MAX_PARTICLES = 150


def init_state():
    return {"particles": [], "prev": None}


def add_particles(particles, x, y):
    for _ in range(SPAWN_PER_FRAME):
        angle = random.uniform(0, 2 * np.pi)
        speed = random.uniform(0.5, 2.5)
        vx = np.cos(angle) * speed
        vy = np.sin(angle) * speed
        life = random.randint(20, 60)
        particles.append({"x": x, "y": y, "vx": vx, "vy": vy, "life": life})


def update_particles(particles):
    alive = []
    for p in particles:
        p["x"] += p["vx"]
        p["y"] += p["vy"]
        p["life"] -= 1
        if p["life"] > 0:
            alive.append(p)
    return alive[-MAX_PARTICLES:]


def draw_particles(frame_bgr, particles):
    for p in particles:
        radius = max(2, int(p["life"] / 12))
        color = (180, 120 + min(p["life"] * 2, 100), 255)
        cv2.circle(frame_bgr, (int(p["x"]), int(p["y"])), radius, color, -1)


def process(frame, state):
    if frame is None:
        return None, state

    # Gradio provides RGB frames
    h, w = frame.shape[:2]
    small_w = max(1, w // 2)
    small_h = max(1, h // 2)
    small = cv2.resize(frame, (small_w, small_h))
    results = hands.process(small)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        tip = hand_landmarks.landmark[8]
        x, y = int(tip.x * w), int(tip.y * h)

        prev = state.get("prev")
        if prev is None:
            sx, sy = x, y
        else:
            sx = int(prev[0] * 0.7 + x * 0.3)
            sy = int(prev[1] * 0.7 + y * 0.3)

        state["prev"] = (sx, sy)
        add_particles(state["particles"], sx, sy)
    else:
        state["prev"] = None

    state["particles"] = update_particles(state["particles"])

    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    if results.multi_hand_landmarks:
        mp_draw.draw_landmarks(frame_bgr, results.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)
    draw_particles(frame_bgr, state["particles"])

    output = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return output, state


with gr.Blocks() as demo:
    gr.Markdown("# Hand Movement Particle Tracker")
    gr.Markdown("Use your webcam to move your hand. The particles follow your hand movement.")
    state = gr.State(init_state())

    with gr.Row():
        cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Webcam")
        out = gr.Image(label="Particle Output")

    cam.stream(process, inputs=[cam, state], outputs=[out, state], api_name=False, queue=False)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, show_api=False)
