import json
import random
import pickle

# Load model
vectorizer, clf = pickle.load(open("chatbot_model.pkl", "rb"))
data = json.load(open("intents.json"))

def get_response(msg):
    X = vectorizer.transform([msg])
    tag = clf.predict(X)[0]

    for intent in data["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])

# Chat Loop
print("Chatbot is running... (type 'quit' to stop)")

while True:
    user = input("You: ")
    if user == "quit":
        break
    print("Bot:", get_response(user))
