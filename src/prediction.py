import pickle
import numpy as np

# Load model
with open('artifacts/model.pkl', 'rb') as file:
    model = pickle.load(file)

# Example input data
data = np.array([
    [8.3252, 41, 6.984, 1.023, 322, 2.555, 37.88, -122.23]
])

# Prediction
prediction = model.predict(data)

print("Predicted House Price :", prediction[0])