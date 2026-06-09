import cv2
import numpy as np
import os
import mediapipe as mp

# === SETUP ===
DATA_DIR = "data"
NUM_SAMPLES = 200  # Number of samples to collect per gesture

# Ask user to type the gesture name
gesture_label = input("✍️ Enter the sign/gesture name (e.g., hello, thankyou): ").strip().lower()

# Create folder
folder_path = os.path.join(DATA_DIR, gesture_label)
os.makedirs(folder_path, exist_ok=True)
print(f"📁 Folder created: {folder_path}")

# Initialize Mediapipe
cap = cv2.VideoCapture(0)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_drawing = mp.solutions.drawing_utils

count = 0
print(f"📷 Show your '{gesture_label}' gesture...")

while cap.isOpened() and count < NUM_SAMPLES:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y])
            landmarks = np.array(landmarks)
            np.save(os.path.join(folder_path, f"{count}.npy"), landmarks)
            count += 1

    cv2.putText(frame, f"Collecting '{gesture_label}': {count}/{NUM_SAMPLES}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("✋ Data Collector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("🛑 Manually stopped.")
        break

cap.release()
cv2.destroyAllWindows()
print(f"✅ Done collecting '{gesture_label}' samples.")
