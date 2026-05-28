from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.training import model
from src.preprocessing import X_test, y_test

# Predictions
predictions = model.predict(X_test)

# Metrics
accuracy = accuracy_score(y_test, predictions)
report = classification_report(
    y_test,
    predictions,
    target_names=load_iris().target_names
)
confusion = confusion_matrix(y_test, predictions)

print("Accuracy:", accuracy)
print("\nClassification Report:\n", report)
print("Confusion Matrix:\n", confusion)
