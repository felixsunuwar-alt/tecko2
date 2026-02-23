import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.utils import to_categorical

DATA_DIR = "dataset"
SEQUENCE_LENGTH = 30

X = []
y = []

for label in os.listdir(DATA_DIR):
    label_path = os.path.join(DATA_DIR, label)

    if os.path.isdir(label_path):
        for file in os.listdir(label_path):
            if file.endswith(".npy"):
                data = np.load(os.path.join(label_path, file))

                if data.shape == (SEQUENCE_LENGTH, 63):
                    X.append(data)
                    y.append(label)

X = np.array(X)
y = np.array(y)

print("X shape:", X.shape)
print("y shape:", y.shape)

encoder = LabelEncoder()
y = encoder.fit_transform(y)
y = to_categorical(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2
)

model = Sequential()
model.add(LSTM(64, return_sequences=False, input_shape=(SEQUENCE_LENGTH, 63)))
model.add(Dense(64, activation="relu"))
model.add(Dense(y.shape[1], activation="softmax"))

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(X_train, y_train, epochs=30, validation_data=(X_test, y_test))

model.save("gesture_model.h5")
np.save("labels.npy", encoder.classes_)

print("Modell sparad")