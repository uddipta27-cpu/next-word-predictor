from pathlib import Path
import pickle
import streamlit as st

from model_utils import load_model_checkpoint, load_tokenizer, predict_next_words

st.set_page_config(page_title="Next Word Prediction", layout="centered")

BASE_DIR = Path(__file__).resolve().parent


# ------------------------------
# Load saved files
# ------------------------------
@st.cache_resource
def load_resources():
    model = load_model_checkpoint(BASE_DIR / "lstm_model.pt")
    tokenizer = load_tokenizer(BASE_DIR / "tokenizer.pkl")
    with open(BASE_DIR / "max_len.pkl", "rb") as f:
        max_len = pickle.load(f)
    return model, tokenizer, max_len


model, tokenizer, max_len = load_resources()


# ------------------------------
# Prediction function
# ------------------------------
def predict_next_word(text: str) -> str:
    predictions = predict_next_words(model, tokenizer, text, max_len=max_len, top_k=1)
    return predictions[0][0] if predictions else ""


# ------------------------------
# Streamlit UI
# ------------------------------
st.title("🧠 Next Word Prediction (LSTM)")
st.write("Enter a sentence and the model will predict the **next word**.")

user_input = st.text_input("✍️ Enter text:", placeholder="Type a sentence here...")

if st.button("Predict Next Word"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        predictions = predict_next_words(model, tokenizer, user_input, max_len=max_len, top_k=5)
        if not predictions:
            st.warning("None of the entered words were found in the model vocabulary. Try common English words.")
        else:
            next_word = predictions[0][0]
            st.success(f"**Predicted Next Word:** {next_word}")
            st.caption("Top suggestions: " + ", ".join(f"{w} ({p:.1%})" for w, p in predictions))

# ------------------------------
# Footer
# ------------------------------
st.markdown("---")
st.caption("LSTM-based Next Word Prediction using Streamlit")
