# app.py

from flask import Flask, render_template, request
import pickle
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

nltk.download('stopwords')

app = Flask(__name__)

# Load Model
model = pickle.load(open("model/twitter_model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

port_stem = PorterStemmer()


def preprocess(text):

    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower().split()

    text = [
        port_stem.stem(word)
        for word in text
        if word not in stopwords.words('english')
    ]

    return " ".join(text)


@app.route("/", methods=["GET", "POST"])
def home():

    result = ""

    if request.method == "POST":

        tweet = request.form["tweet"]

        clean = preprocess(tweet)

        vector = vectorizer.transform([clean])

        prediction = model.predict(vector)[0]

        if prediction == 1:
            result = "Positive 😊"
        else:
            result = "Negative 😞"

    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)
