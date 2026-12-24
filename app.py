import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import streamlit as st
import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.sequence import pad_sequences
from huggingface_hub import hf_hub_download

st.set_page_config(page_title="Next Word Prediction")
st.title("Next Word Prediction")
st.write("Sherlock Holmes tarzında sonraki kelimeleri tahmin et.")

REPO = "selimyildirim18/Next-Word-Prediction"

@st.cache_resource
def load_model():
    try:
        weights_path = hf_hub_download(repo_id=REPO, filename="sherlock_model.weights.h5")
        tok_path = hf_hub_download(repo_id=REPO, filename="tokenizer.pkl")
        maxlen_path = hf_hub_download(repo_id=REPO, filename="max_len.pkl")

        with open(tok_path, "rb") as f:
            tok = pickle.load(f)

        with open(maxlen_path, "rb") as f:
            max_len = pickle.load(f)

        total_words = len(tok.word_index) + 1

        model = Sequential([
            Embedding(total_words, 100, input_length=max_len - 1),
            LSTM(150),
            Dense(total_words, activation="softmax")
        ])
        model.build((None, max_len - 1))
        model.load_weights(weights_path)

        return model, tok, max_len

    except Exception as e:
        st.error(f"Model yuklenemedi: {e}")
        return None, None, None

with st.spinner("Loading model..."):
    model, tok, max_len = load_model()

idx2word = {v: k for k, v in tok.word_index.items()} if tok else {}

def pred_next(seed, n=3):
    res = seed
    for _ in range(n):
        seq = tok.texts_to_sequences([res])[0]
        seq = pad_sequences([seq], maxlen=max_len - 1, padding="pre")
        pred_id = int(np.argmax(model.predict(seq, verbose=0), axis=-1)[0])
        res += " " + idx2word.get(pred_id, "")
    return res

if model is not None:
    seed = st.text_input("Seed Text", placeholder="e.g. I will leave if they")

    n_words = st.slider("Number of words to predict", 1, 20, 5)

    if st.button("Predict"):
        if not seed.strip():
            st.warning("Please enter a seed text.")
        else:
            with st.spinner("Generating..."):
                res = pred_next(seed.strip(), n=n_words)

            st.subheader("Generated Text")
            orig = seed.strip()
            pred = res[len(orig):]
            st.markdown(f"{orig} **{pred}**")

    st.divider()
    st.subheader("Example Seeds")
    examples = [
        "I will leave if they",
        "I am going to",
        "She looked at",
        "He was trying to",
        "It was clear that the"
    ]

    for ex in examples:
        if st.button(ex):
            res = pred_next(ex, n=5)
            orig = ex
            pred = res[len(orig):]
            st.markdown(f"{orig} **{pred}**")
