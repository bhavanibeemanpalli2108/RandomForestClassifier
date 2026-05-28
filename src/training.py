from sklearn.ensemble import RandomForestClassifier
import pickle
import os

from src.preprocessing import X_train, y_train

# Create model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Save model
os.makedirs('artifacts', exist_ok=True)
with open('artifacts/model.pkl', 'wb') as file:
    pickle.dump(model, file)

print("Model trained successfully")
