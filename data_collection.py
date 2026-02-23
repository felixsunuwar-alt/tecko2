import cv2
import mediapipe as mp
import numpy as np
import os

DATA_DIR = "dataset"
SEQUENCE_LENGTH = 30
WORDS = {ord("1"): "HELLO", ord("2"): "YES", ord("3"): "NO"}

os.makedirs(DATA_DIR, exist_ok=True)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

print("Tryck 1=HELLO 2=YES 3=NO | Q för avsluta")

sequence = []
current_word = None
recording = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            if recording:
                sequence.append(landmarks)

    if recording:
        cv2.putText(frame, f"RECORDING {current_word} ({len(sequence)}/{SEQUENCE_LENGTH})",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        if len(sequence) == SEQUENCE_LENGTH:
            word_dir = os.path.join(DATA_DIR, current_word)
            os.makedirs(word_dir, exist_ok=True)

            file_count = len(os.listdir(word_dir))
            np.save(os.path.join(word_dir, f"{file_count}.npy"), np.array(sequence))

            print(f"Sparade sekvens för {current_word}")

            sequence = []
            recording = False

    cv2.imshow("Data Collection", frame)
    key = cv2.waitKey(1) & 0xFF

    if key in WORDS:
        current_word = WORDS[key]
        recording = True
        sequence = []

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()