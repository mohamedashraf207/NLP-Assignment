import re, json, pickle
import numpy as np
import streamlit as st
import nltk, emoji, contractions
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

for pkg in ["stopwords", "wordnet", "omw-1.4", "punkt", "punkt_tab"]:
    nltk.download(pkg, quiet=True)

SAVED = "saved_models"
stop_words = set(stopwords.words("english")) - {"not", "no", "nor", "never"}
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = contractions.fix(text)
    text = text.replace("#", "")
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return " ".join(tokens)

@st.cache_resource
def load_common():
    with open(f"{SAVED}/label_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    with open(f"{SAVED}/keras_tokenizer.pkl", "rb") as f:
        tok = pickle.load(f)
    with open(f"{SAVED}/sequence_config.json") as f:
        cfg = json.load(f)
    return le, tok, cfg

@st.cache_resource
def load_keras(name):
    return tf.keras.models.load_model(f"{SAVED}/{name}.keras")

@st.cache_resource
def load_bert():
    path = f"{SAVED}/bert_sentiment_model"
    return AutoTokenizer.from_pretrained(path), AutoModelForSequenceClassification.from_pretrained(path)

def predict_keras(model_name, text, tok, cfg):
    cleaned = clean_text(text)
    seq = pad_sequences(tok.texts_to_sequences([cleaned]), maxlen=cfg["max_len"],
                        padding="post", truncating="post")
    return load_keras(model_name).predict(seq, verbose=0)[0]

def predict_bert(text):
    tokenizer, model = load_bert()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        logits = model(**inputs).logits
    return torch.softmax(logits, dim=1)[0].numpy()

st.set_page_config(page_title="COVID-19 Tweet Sentiment", page_icon="🦠")
st.title("COVID-19 Tweet Sentiment Analysis")

le, tok, cfg = load_common()

text = st.text_area("Enter a tweet or any text:", height=140)
model_choice = st.selectbox("Choose a model:", ["LSTM", "RNN", "BERT/DistilBERT"])

if st.button("Predict"):
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        with st.spinner("Predicting..."):
            if model_choice == "LSTM":
                probs = predict_keras("lstm_model", text, tok, cfg)
            elif model_choice == "RNN":
                probs = predict_keras("rnn_model", text, tok, cfg)
            else:
                probs = predict_bert(text)

        idx = int(np.argmax(probs))
        st.subheader(f"Predicted sentiment: {le.classes_[idx]}")
        st.metric("Confidence", f"{probs[idx] * 100:.2f}%")
        st.write("Class probabilities:")
        st.bar_chart({c: float(p) for c, p in zip(le.classes_, probs)})
        for c, p in zip(le.classes_, probs):
            st.write(f"- {c}: {p * 100:.2f}%")