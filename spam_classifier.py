# Import Libraries
import pandas as pd
import numpy as np
import nltk
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

nltk.download('stopwords')
from nltk.corpus import stopwords

# -----------------------------
# Load Dataset
# -----------------------------
# Download dataset from Kaggle or use SMS spam dataset CSV
data = pd.read_csv("spam.csv", encoding='latin-1')

# Keep only required columns
data = data[['v1', 'v2']]
data.columns = ['label', 'message']

# Convert labels spam -> 1, ham -> 0
data['label'] = data['label'].map({'spam':1, 'ham':0})

print(data.head())

# -----------------------------
# Text Preprocessing Function
# -----------------------------
def clean_text(text):
    text = text.lower()  # convert to lowercase
    text = ''.join([char for char in text if char not in string.punctuation])
    
    words = text.split()
    words = [word for word in words if word not in stopwords.words('english')]
    
    return " ".join(words)

data['message'] = data['message'].apply(clean_text)

# -----------------------------
# Convert Text → Numbers using TF-IDF
# -----------------------------
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data['message'])
y = data['label']

# -----------------------------
# Split Data
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# -----------------------------
# Train Model (Naive Bayes)
# -----------------------------
model = MultinomialNB()
model.fit(X_train, y_train)

# -----------------------------
# Test Model
# -----------------------------
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nReport:\n", classification_report(y_test, y_pred))

# -----------------------------
# Predict New Email
# -----------------------------
def predict_email(msg):
    msg = clean_text(msg)
    msg_vector = vectorizer.transform([msg])
    prediction = model.predict(msg_vector)

    if prediction[0] == 1:
        return "Spam Email"
    else:
        return "Not Spam (Ham)"

# Example Test
test_msg = input("\nEnter Email Text: ")
print(predict_email(test_msg))