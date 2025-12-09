import json
import random
import nltk
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.svm import SVC

nltk.download("punkt")

# Load data
data = json.load(open("intents.json"))

patterns = []
labels = []

for intent in data['intents']:
    for p in intent['patterns']:
        patterns.append(p)
        labels.append(intent['tag'])

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(patterns)
clf = SVC(kernel='linear')
clf.fit(X, labels)

# Save model
import pickle
pickle.dump((vectorizer, clf), open("chatbot_model.pkl", "wb"))

print("Model trained successfully!")
