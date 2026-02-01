import streamlit as st
import re
import joblib
import numpy as np
import nltk
from nltk.corpus import words

# Download word list if not already available
nltk.download('words')

# Load English words
english_words = set(words.words())

# Load pre-trained components
svm_model = joblib.load('svm_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')
label_encoder = joblib.load('label_encoder.pkl')
scaler = joblib.load('scaler.pkl')

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text.strip()

# Enhanced meaningless/gibberish checker
def is_meaningless(review):
    review = review.strip()

    # Raw length check
    if len(review) < 10:
        return True

    word_list = review.split()
    word_count = len(word_list)

    if word_count < 3:
        return True

    # Check ratio of real English words
    real_words = [word for word in word_list if word in english_words]
    real_word_ratio = len(real_words) / word_count if word_count > 0 else 0

    # Count special characters and digits
    special_num_count = len(re.findall(r"[^a-zA-Z\s]", review))
    total_chars = len(review)
    special_char_ratio = special_num_count / total_chars if total_chars > 0 else 0

    # Flag as meaningless if mostly non-words or gibberish
    if real_word_ratio < 0.3 or special_char_ratio > 0.5:
        return True

    return False

# Review prediction function
def predict_review(review):
    cleaned_review = clean_text(review)

    if is_meaningless(review):  # use original (uncleaned) text for special char detection
        return "❌ This is a fake review. "

    # Vectorize
    review_vectorized = vectorizer.transform([cleaned_review]).toarray()

    # Default rating
    default_rating = 5
    rating_scaled = scaler.transform([[default_rating]])

    # Combine
    input_data = np.concatenate([review_vectorized, rating_scaled], axis=1)

    # Predict
    prediction = svm_model.predict(input_data)
    predicted_label = label_encoder.inverse_transform(prediction)

    if predicted_label[0] == 'OR':
        return "✅ This is a real review."
    else:
        return "❌ This is a fake review."

# Streamlit UI
st.set_page_config(page_title="Fake Review Detector", page_icon="🕵️")
st.title("🕵️ Fake Review Detection")

review = st.text_area("✍️ Enter a product review below:")

if st.button("🔍 Check Review"):
    if review.strip():
        result = predict_review(review)
        st.markdown(f"### Result: {result}")
    else:
        st.warning("⚠️ Please enter a review before clicking the button.")













