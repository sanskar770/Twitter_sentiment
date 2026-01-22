# train.py
# Train Twitter Sentiment Analysis Model (Fast Version)

import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


print("=" * 50)
print("Twitter Sentiment Analysis - Training Started")
print("=" * 50)


# --------------------------------------------------
# 1. Load Preprocessed Dataset
# --------------------------------------------------

print("Loading preprocessed dataset...")

# File must be in same folder
data = pd.read_pickle("twitter_data_stemmed.pkl")

print("Dataset Loaded Successfully!")
print("Total Samples:", len(data))


# --------------------------------------------------
# 2. Features & Labels
# --------------------------------------------------

X = data["stemmed_content"]   # Input text
Y = data["target"]            # Output labels (0/1)


# --------------------------------------------------
# 3. Train-Test Split
# --------------------------------------------------

print("Splitting dataset...")

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    stratify=Y,
    random_state=42
)

print("Training Samples:", len(X_train))
print("Testing Samples :", len(X_test))


# --------------------------------------------------
# 4. TF-IDF Vectorization
# --------------------------------------------------

print("Vectorizing text using TF-IDF...")

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),   # Use unigrams + bigrams (better accuracy)
    sublinear_tf=True
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("Vectorization Completed!")


# --------------------------------------------------
# 5. Model Training
# --------------------------------------------------

print("Training Logistic Regression model...")

model = LogisticRegression(
    max_iter=1000,
    solver="lbfgs",
    n_jobs=-1
)

model.fit(X_train_vec, Y_train)

print("Model Training Completed!")


# --------------------------------------------------
# 6. Model Evaluation
# --------------------------------------------------

print("Evaluating model...")

train_pred = model.predict(X_train_vec)
test_pred = model.predict(X_test_vec)

train_acc = accuracy_score(Y_train, train_pred)
test_acc = accuracy_score(Y_test, test_pred)

print("-" * 40)
print(f"Training Accuracy : {train_acc:.4f}")
print(f"Testing Accuracy  : {test_acc:.4f}")
print("-" * 40)


# --------------------------------------------------
# 7. Save Model & Vectorizer
# --------------------------------------------------

print("Saving model and vectorizer...")

pickle.dump(model, open("twitter_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Files Saved:")
print(" - twitter_model.pkl")
print(" - vectorizer.pkl")


print("=" * 50)
print("Training Completed Successfully 🚀")
print("=" * 50)
