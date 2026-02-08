import random
import time

import cv2
import mediapipe as mp
import numpy as np

# Simple hand-tracking particle visualizer.
# Press 'q' to quit.

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Check camera permissions.")

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6,
)

particles = []
max_particles = 300
spawn_per_frame = 6
prev_x, prev_y = None, None


def add_particles(x, y):
    for _ in range(spawn_per_frame):
        angle = random.uniform(0, 2 * np.pi)
        speed = random.uniform(0.5, 2.5)
        vx = np.cos(angle) * speed
        vy = np.sin(angle) * speed
        life = random.randint(20, 60)
        particles.append([x, y, vx, vy, life])


def update_particles():
    alive = []
    for p in particles:
        p[0] += p[2]
        p[1] += p[3]
        p[4] -= 1
        if p[4] > 0:
            alive.append(p)
    return alive


while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]
        # Index finger tip landmark
        tip = hand_landmarks.landmark[8]
        x, y = int(tip.x * w), int(tip.y * h)

        if prev_x is None:
            smooth_x, smooth_y = x, y
        else:
            smooth_x = int(prev_x * 0.7 + x * 0.3)
            smooth_y = int(prev_y * 0.7 + y * 0.3)

        prev_x, prev_y = smooth_x, smooth_y
        add_particles(smooth_x, smooth_y)

        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
    else:
        prev_x, prev_y = None, None

    particles = update_particles()
    if len(particles) > max_particles:
        particles = particles[-max_particles:]

    for x, y, _, _, life in particles:
        radius = max(2, int(life / 12))
        color = (180, 120 + min(life * 2, 100), 255)
        cv2.circle(frame, (int(x), int(y)), radius, color, -1)

    cv2.putText(
        frame,
        "Hand Particle Tracker - press q to quit",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (230, 230, 230),
        2,
    )

    cv2.imshow("Hand Particle Tracker", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
