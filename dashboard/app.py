import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sentiment.sentiment import get_textblob_sentiment

st.set_page_config(page_title="KI-Trading Dashboard", layout="wide")
st.title("📈 KI-Tradingstrategie – Multi-Aktien Analyse")

data = pd.read_csv("data/trained_data.csv")
tickers = data["Ticker"].unique()
selected = st.sidebar.selectbox("Wähle eine Aktie", tickers)
subset = data[data["Ticker"] == selected]

tab1, tab2, tab3 = st.tabs(["📊 Performance", "🔍 Signale", "🧠 Sentiment"])

with tab1:
    st.metric("Letzter Kurs", f"${subset['Close'].iloc[-1]:.2f}")
    st.metric("Strategie-Rendite", f"{subset['Prediction'].mean():.2%}")
    st.line_chart((1 + subset["Return"]).cumprod())

with tab2:
    st.dataframe(subset[["Date", "Prediction", "Momentum", "Return"]].tail(10))

with tab3:
    news_text = st.text_area("🔎 News oder Tweet eingeben")
    if news_text:
        score = get_textblob_sentiment(news_text)
        st.metric("TextBlob Sentiment", f"{score:.2f}")
        if score > 0.2:
            st.success("✅ Positives Sentiment – Kauf erwägen")
        else:
            st.warning("⚠️ Neutrales oder negatives Sentiment")
