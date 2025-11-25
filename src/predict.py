import joblib
import re
from nltk.corpus import stopwords
import nltk

nltk.download('stopwords')

# Load saved model and vectorizer
model = joblib.load("models/ensemble_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# Cleaning functions (same as training)
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def remove_stopwords(text):
    stop_words = set(stopwords.words('english'))
    words = text.split()
    filtered_words = [word for word in words if word not in stop_words]
    return " ".join(filtered_words)

def preprocess_input(text):
    text = clean_text(text)
    text = remove_stopwords(text)
    return text

# Prediction function
def predict_job(text):
    processed_text = preprocess_input(text)
    vector = vectorizer.transform([processed_text])
    prediction = model.predict(vector)[0]
    probability = model.predict_proba(vector)[0]

    if probability[1] > 0.35:
        return "❌ FAKE JOB", probability[1]
    else:
        return "✅ REAL JOB", probability[0]

if __name__ == "__main__":
    print("=== Intelligent Fraud Job Classification System ===")
    job_post = input("\nPaste Job Description:\n")

    result, confidence = predict_job(job_post)

    print("\n==============================")
    print("Prediction:", result)
    print("Confidence Score:", round(confidence * 100, 2), "%")
    print("==============================")
