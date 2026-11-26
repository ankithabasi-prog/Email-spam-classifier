import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# Create model folder
os.makedirs("model", exist_ok=True)

print("Loading Spam Dataset...")

# Download dataset
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"

data = pd.read_csv(
    url,
    sep="\t",
    header=None,
    names=["label", "message"]
)

print("Dataset loaded successfully!")
print("Total messages:", len(data))

# Convert labels
data["label"] = data["label"].map({
    "ham": 0,
    "spam": 1
})

data = data.dropna()

# Input and output
X = data["message"]
y = data["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Machine Learning Model...")

# Create ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2
    )),
    ("classifier", MultinomialNB())
])

# Train model
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Training Completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Not Spam", "Spam"]
))

# Save trained model
joblib.dump(model, "model/spam_model.pkl")

print("\nModel saved successfully!")
print("File: model/spam_model.pkl")

# Test sample emails
test_messages = [
    "Congratulations! You won a free prize. Claim now!",
    "Hello, please attend the project meeting tomorrow.",
    "Urgent! Verify your bank account immediately."
]

print("\nSample Predictions:")

for message in test_messages:

    prediction = model.predict([message])[0]

    probability = model.predict_proba([message])[0].max()

    result = "SPAM" if prediction == 1 else "NOT SPAM"

    print("\nMessage:", message)
    print("Prediction:", result)
    print("Confidence:", round(probability * 100, 2), "%")