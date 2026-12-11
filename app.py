import os
from pathlib import Path
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from llm_utils import (
    generate_response, classify_tweet, get_model_id,
    count_tokens, SUPPORTED_SENTIMENTS
)

ROOT = Path(__file__).resolve().parent
FEEDBACK_PATH = ROOT / "results" / "feedback.csv"
load_dotenv(ROOT / ".env")

st.set_page_config(
    page_title="Airline Sentiment | GenAI Prompt Lab",
    page_icon="✈️",
    layout="wide"
)

st.title("✈️ Airline Sentiment — GenAI Prompt Lab")
st.caption("A practical study of prompt engineering, Gemini model settings and AI-powered airline tweet classification.")

api_key = os.getenv("GEMINI_API_KEY", "").strip()
model_id = get_model_id()
if not api_key or api_key == "PASTE_YOUR_GEMINI_API_KEY_HERE":
    st.warning("Gemini API key not configured. Add your key to the .env file to enable live Gemini calls.")
else:
    st.success(f"Gemini connection configured · Model: `{model_id}`")

tab_play, tab_classify, tab_feedback, tab_about = st.tabs(
    ["🧪 Playground", "✈️ Tweet Classifier", "📊 Feedback Dashboard", "ℹ️ About"]
)

def save_feedback(rating, technique, comment):
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([{
        "timestamp": pd.Timestamp.now().isoformat(timespec="seconds"),
        "rating": int(rating),
        "technique": technique,
        "comment": comment.strip()
    }])
    if FEEDBACK_PATH.exists():
        row.to_csv(FEEDBACK_PATH, mode="a", header=False, index=False)
    else:
        row.to_csv(FEEDBACK_PATH, index=False)

with tab_play:
    st.subheader("Prompt Playground")
    prompt = st.text_area("Enter your prompt", height=150, placeholder="You are an airline customer-support analyst. Classify the sentiment...")
    col1, col2, col3 = st.columns(3)
    with col1:
        technique = st.selectbox("Prompt technique", ["Zero-shot", "One-shot", "Few-shot", "Role + JSON", "Reasoning request"])
    with col2:
        temperature = st.slider("Temperature", 0.0, 2.0, 0.2, 0.1)
    with col3:
        max_tokens = st.slider("Maximum output tokens", 32, 1024, 256, 32)
    top_p = st.slider("Top-P", 0.0, 1.0, 0.95, 0.05)
    top_k = st.number_input("Top-K (optional)", min_value=1, max_value=100, value=40)
    if st.button("Generate response", type="primary", key="playground_generate"):
        if not prompt.strip():
            st.error("Please enter a prompt first.")
        else:
            try:
                with st.spinner("Gemini is generating a response..."):
                    result = generate_response(
                        prompt, temperature=temperature, top_p=top_p,
                        top_k=int(top_k), max_output_tokens=max_tokens
                    )
                st.markdown("**Gemini response**")
                st.write(result["text"])
                m1, m2, m3 = st.columns(3)
                m1.metric("Input tokens", result.get("input_tokens", "N/A"))
                m2.metric("Output tokens", result.get("output_tokens", "N/A"))
                m3.metric("Latency", f'{result["latency_seconds"]:.2f}s')
            except Exception as exc:
                st.error(f"Gemini request failed: {exc}")

with tab_classify:
    st.subheader("Airline Tweet Classifier")
    tweet = st.text_area("Paste an airline-related tweet", height=120, placeholder="The flight was delayed again...")
    if st.button("Classify tweet", type="primary"):
        if not tweet.strip():
            st.error("Please enter a tweet.")
        else:
            try:
                with st.spinner("Classifying sentiment..."):
                    result = classify_tweet(tweet)
                st.metric("Predicted sentiment", result["sentiment"].upper())
                st.write(result.get("explanation", ""))
                with st.expander("View prompt and raw model output"):
                    st.code(result["prompt"])
                    st.code(result["raw_response"])
            except Exception as exc:
                st.error(f"Classification failed: {exc}")

with tab_feedback:
    st.subheader("Feedback Dashboard")
    if FEEDBACK_PATH.exists():
        feedback = pd.read_csv(FEEDBACK_PATH)
        if not feedback.empty:
            positive_rate = (feedback["rating"] >= 4).mean() * 100
            c1, c2, c3 = st.columns(3)
            c1.metric("Total ratings", len(feedback))
            c2.metric("Positive rate", f"{positive_rate:.1f}%")
            c3.metric("Average rating", f'{feedback["rating"].mean():.2f}/5')
            st.bar_chart(feedback.groupby("technique")["rating"].mean())
            st.dataframe(feedback, use_container_width=True)
            st.download_button(
                "Download feedback CSV",
                feedback.to_csv(index=False).encode("utf-8"),
                file_name="feedback.csv",
                mime="text/csv"
            )
        else:
            st.info("No feedback ratings yet.")
    else:
        st.info("No feedback file yet. Submit a rating below after testing a prompt.")

    st.divider()
    st.markdown("**Rate the latest prompt experience**")
    with st.form("feedback_form"):
        rating = st.slider("Your rating", 1, 5, 4)
        rated_technique = st.selectbox("Technique used", ["Zero-shot", "One-shot", "Few-shot", "Role + JSON", "Reasoning request"])
        comment = st.text_input("Optional comment")
        submitted = st.form_submit_button("Submit rating")
        if submitted:
            save_feedback(rating, rated_technique, comment)
            st.success("Feedback saved.")

with tab_about:
    st.subheader("About this project")
    st.markdown("""
    This practical explores how prompt design and generation settings influence
    Gemini's classification of airline-related tweets.

    **Study areas**
    - Zero-shot, one-shot, few-shot, role-based JSON and reasoning-oriented prompts
    - Temperature, Top-P, Top-K, output limits and repeatability
    - Accuracy, macro-F1, invalid output rate, token usage and latency
    - Human feedback and prompt improvement

    **Dataset:** Twitter US Airline Sentiment (Crowdflower/Kaggle).
    The evaluation sample contains 30 held-out tweets: 10 from each sentiment class.
    """)
    st.caption("Educational project · No personal data should be entered.")
