import streamlit as st
import pandas as pd
import joblib
import re
from pathlib import Path

# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Amazon Review Sentiment Analysis",
    page_icon="⭐",
    layout="wide"
)

# --------------------------------
# 2. LOAD MODEL
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "models" /
    "amazon_review_prediction_bundle.pkl"
)

@st.cache_resource
def load_model():

    bundle = joblib.load(MODEL_PATH)

    return bundle["model"], bundle["vectorizer"]


model, vectorizer = load_model()

# --------------------------------
# 3. TEXT PREPROCESSING
# --------------------------------

def preprocess_text(text):

    text = text.lower()

    text = re.sub(r"<.*?>", " ", text)

    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text
    )

    text = re.sub(
        r"[^a-zA-Z\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text

# --------------------------------
# 4. SENTIMENT MAPPING
# --------------------------------

def rating_to_sentiment(rating):

    if rating in [1, 2]:
        return "Negative"

    elif rating == 3:
        return "Neutral"

    else:
        return "Positive"

# --------------------------------
# 5. PREDICTION FUNCTION
# --------------------------------

def predict_review(review):

    processed = preprocess_text(review)

    if not processed:
        raise ValueError(
            "Review has no usable text."
        )

    vector = vectorizer.transform([processed])

    prediction = model.predict(vector)[0]

    sentiment = rating_to_sentiment(
        int(prediction)
    )

    confidence = None

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(vector)[0]

        confidence = float(probabilities.max()) * 100

    return int(prediction), sentiment, confidence

# --------------------------------
# 6. APPLICATION TITLE
# --------------------------------

st.title("⭐ Amazon Review Sentiment Analysis")

st.write(
    "Analyze customer reviews using "
    "Natural Language Processing and Machine Learning."
)

st.divider()

# --------------------------------
# 7. SIDEBAR
# --------------------------------

st.sidebar.title("About Project")

st.sidebar.write(
    "This application predicts customer "
    "review ratings using a trained ML model."
)

st.sidebar.write("Model: " + type(model).__name__)

st.sidebar.write("Features: TF-IDF")

# --------------------------------
# 8. SINGLE REVIEW PREDICTION
# --------------------------------

st.subheader("Single Review Prediction")

review = st.text_area(
    "Enter Customer Review",
    placeholder="Enter your review here..."
)

if st.button("Predict Sentiment"):

    if not review.strip():

        st.warning("Please enter a review.")

    else:

        try:

            rating, sentiment, confidence = (
                predict_review(review)
            )

            st.success("Prediction Completed!")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Predicted Rating",
                    f"{rating} / 5"
                )

            with col2:

                st.metric(
                    "Predicted Sentiment",
                    sentiment
                )

            if confidence is not None:

                st.metric(
                    "Maximum Class Probability",
                    f"{confidence:.2f}%"
                )

        except ValueError as error:

            st.error(str(error))

# --------------------------------
# 9. MULTIPLE REVIEW PREDICTION
# --------------------------------

st.divider()

st.subheader("Multiple Reviews Prediction")

reviews_text = st.text_area(
    "Enter multiple reviews (one review per line)",
    placeholder="Excellent product\nBad quality\nAverage product"
)

if st.button("Analyze Multiple Reviews"):

    reviews = [
        line.strip()
        for line in reviews_text.splitlines()
        if line.strip()
    ]

    if not reviews:

        st.warning("Please enter at least one review.")

    else:

        processed = [
            preprocess_text(review)
            for review in reviews
        ]

        if any(not text for text in processed):

            st.error(
                "Some reviews contain no usable text."
            )

        else:

            vectors = vectorizer.transform(processed)

            predictions = model.predict(vectors)

            results = []

            for review, rating in zip(
                reviews,
                predictions
            ):

                rating = int(rating)

                results.append({
                    "Review": review,
                    "Predicted Rating": rating,
                    "Sentiment": rating_to_sentiment(rating)
                })

            result_df = pd.DataFrame(results)

            st.dataframe(
                result_df,
                use_container_width=True
            )

            csv = result_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Predictions CSV",
                data=csv,
                file_name="sentiment_predictions.csv",
                mime="text/csv"
            )

st.divider()

st.caption(
    "Built using Python, Streamlit, NLP, TF-IDF and Machine Learning."
)