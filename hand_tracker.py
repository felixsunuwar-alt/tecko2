import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model
import os

SEQUENCE_LENGTH = 30

model = load_model("gesture_model.h5")
labels = np.load("labels.npy")

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

sequence = []
sentence = []
predictions = []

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

            sequence.append(landmarks)
            if len(sequence) > SEQUENCE_LENGTH:
                sequence.pop(0)

            if len(sequence) == SEQUENCE_LENGTH:
                input_data = np.expand_dims(sequence, axis=0)
                prediction = model.predict(input_data, verbose=0)[0]

                predicted_index = np.argmax(prediction)
                confidence = prediction[predicted_index]
                predicted_word = labels[predicted_index]

                predictions.append(predicted_word)
                if len(predictions) > 5:
                    predictions.pop(0)

                if predictions.count(predicted_word) == 5 and confidence > 0.8:
                    if len(sentence) == 0 or sentence[-1] != predicted_word:
                        sentence.append(predicted_word)

    cv2.rectangle(frame, (0, 0), (640, 60), (0, 0, 0), -1)
    cv2.putText(frame, " ".join(sentence), (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Teckentolk", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()