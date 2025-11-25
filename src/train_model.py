import pandas as pd
import joblib
import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from imblearn.over_sampling import SMOTE
from preprocess import preprocess_data
import sys


print("📥 Loading and preprocessing data...")

# 1. Load preprocessed data
# Using merged dataset with all your data sources combined (50,058 records)
data = preprocess_data('dataset/merged_all_datasets.csv')
X = data['clean_text']
y = data['fraudulent']

print("🔠 Vectorizing text using advanced TF-IDF...")

# 2. Advanced TF-IDF Vectorizer with improved parameters
vectorizer = TfidfVectorizer(
    max_features=15000,
    ngram_range=(1, 2),  # Reduced from (1,3) to avoid overfitting
    min_df=2,
    max_df=0.85,
    sublinear_tf=True,  # Use sublinear scaling for better feature representation
    use_idf=True
)
X_vectorized = vectorizer.fit_transform(X)

print("⚖️ Applying SMOTE for class balancing...")

# 3. Balance dataset
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_vectorized, y)

print("✂️ Splitting dataset...")

# 4. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled,
    y_resampled,
    test_size=0.2,
    random_state=42
)

print("🧠 Initializing base models...")

# 5. Individual Models with balanced parameters
dt = DecisionTreeClassifier(
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=4,
    class_weight='balanced',  # Auto-balance instead of over-weighting
    random_state=42
)

rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight='balanced',  # Auto-balance for better generalization
    n_jobs=-1,
    random_state=42
)

lr = LogisticRegression(
    max_iter=1000,
    C=1.0,  # Regularization parameter
    class_weight='balanced',
    solver='liblinear',
    random_state=42
)

print("🤝 Creating Ensemble Voting Model...")

# 6. Ensemble Voting Classifier
model = VotingClassifier(
    estimators=[
        ('dt', dt),
        ('rf', rf),
        ('lr', lr)
    ],
    voting='soft'
)

print("🚀 Training Ensemble Model...")

# 7. Train model
model.fit(X_train, y_train)

print("📊 Evaluating model...")

# 8. Evaluation
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred, output_dict=True)

print("\n================ MODEL PERFORMANCE ================")
print("Accuracy :", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")
print("Recall   :", round(recall * 100, 2), "%")
print("F1 Score :", round(f1 * 100, 2), "%")
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
print("===================================================")

print("💾 Saving model and vectorizer...")

# 9. Save model and vectorizer
joblib.dump(model, 'models/ensemble_model.pkl')
joblib.dump(vectorizer, 'models/tfidf_vectorizer.pkl')

# ✅ SAVE FULL METRICS FOR STREAMLIT ANALYTICS
metrics = {
    "ensemble": {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": conf_matrix.tolist(),
        "classification_report": class_report
    }
}

with open("models/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\n✅ metrics.json created with full analytics data")
print("✅ Ensemble model & vectorizer saved successfully")
print("Training Complete ✅")