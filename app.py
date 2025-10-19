# app.py
# Simple FAQ Chatbot using Flask and Scikit-Learn (No NLTK)

from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# -------------------------
# FAQ data
# -------------------------
faqs = {
    "What are your business hours?": "We are open from 9 AM to 6 PM, Monday to Saturday.",
    "Where are you located?": "We are located in Lahore, Pakistan.",
    "How can I contact customer support?": "You can email us at support@example.com or call +92-300-1234567.",
    "What payment methods do you accept?": "We accept Visa, MasterCard, and online bank transfers.",
    "Do you offer international shipping?": "Yes, we offer worldwide shipping.",
    "How can I track my order?": "After placing your order, you'll receive a tracking link via email.",
    "What is your return policy?": "You can return products within 14 days of purchase with original packaging.",
}

questions = list(faqs.keys())
answers = list(faqs.values())

# -------------------------
# Chatbot function
# -------------------------
def chatbot_response(user_input):
    vectorizer = TfidfVectorizer()
    all_text = questions + [user_input]
    tfidf = vectorizer.fit_transform(all_text)
    similarity = cosine_similarity(tfidf[-1], tfidf[:-1])
    index = similarity.argmax()
    score = similarity[0, index]
    if score > 0.3:
        return answers[index]
    else:
        return "I'm sorry, I couldn't find an answer to that question."

# -------------------------
# Routes
# -------------------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/get", methods=["POST"])
def get_bot_response():
    user_input = request.form["user_input"]
    response = chatbot_response(user_input)
    return render_template("index.html", user_input=user_input, bot_response=response)

# -------------------------
if __name__ == "__main__":
    app.run(debug=True)
