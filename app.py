import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import string
import plotly.express as px
from sklearn.metrics.pairwise import cosine_similarity
from google import genai

# Page Configuration
st.set_page_config(page_title="Netflix AI Content Clustering & Recommender", page_icon="🎬", layout="wide")

# Load Saved Models & Data
@st.cache_resource
def load_assets():
    df = pd.read_csv('netflix_clustered_data.csv')
    tfidf = joblib.load('tfidf_vectorizer.pkl')
    svd = joblib.load('svd_reducer.pkl')
    kmeans = joblib.load('kmeans_netflix_model.pkl')
    tfidf_matrix = tfidf.transform(df['final_clean_text'].fillna(''))
    return df, tfidf, svd, kmeans, tfidf_matrix

df, tfidf, svd, kmeans, tfidf_matrix = load_assets()

# Simple Text Cleaner for Live User Input
def clean_input_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|\w*\d\w*', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    return re.sub(r'\s+', ' ', text).strip()

# Sidebar
st.sidebar.title("🎬 Netflix ML Explorer")
page = st.sidebar.radio("Select Module:", [
    "📊 EDA & Strategy Dashboard",
    "🎯 Similar Content Recommender",
    "🧠 Live Plot Cluster Predictor + Gemini AI"
])

# Optional Gemini API Key in Sidebar for AI Explanation
api_key = st.sidebar.text_input("Gemini API Key (Optional for AI Strategy):", type="password")

# ---------------- PAGE 1: EDA DASHBOARD ----------------
if page == "📊 EDA & Strategy Dashboard":
    st.title("📊 Netflix Catalog EDA & Content Strategy")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Titles", f"{len(df):,}")
    c2.metric("Movies", f"{(df['type'] == 'Movie').sum():,}")
    c3.metric("TV Shows", f"{(df['type'] == 'TV Show').sum():,}")
    c4.metric("Total Clusters", df['kmeans_tuned_cluster'].nunique())

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        yearly = df.groupby(['year_added', 'type']).size().reset_index(name='Titles')
        fig1 = px.line(yearly, x='year_added', y='Titles', color='type', markers=True,
                       title="Movies vs. TV Shows Added Over Years",
                       color_discrete_sequence=['#E50914', '#221F1F'])
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        cluster_dist = df['kmeans_tuned_cluster'].value_counts().reset_index()
        cluster_dist.columns = ['Cluster', 'Count']
        fig2 = px.bar(cluster_dist, x='Cluster', y='Count',
                      title="Titles Distribution Across 6 K-Means Clusters",
                      color_discrete_sequence=['#E50914'])
        st.plotly_chart(fig2, use_container_width=True)

# ---------------- PAGE 2: CONTENT RECOMMENDER ----------------
elif page == "🎯 Similar Content Recommender":
    st.title("🎯 Content-Based Recommendation Engine")
    selected_title = st.selectbox("Select a Movie or TV Show:", sorted(df['title'].unique()))
    num_recs = st.slider("How many recommendations?", 3, 10, 5)

    if st.button("Find Similar Titles"):
        idx = df[df['title'] == selected_title].index[0]
        row = df.iloc[idx]
        st.info(f"**{row['title']}** ({row['type']} | {row['release_year']} | {row['rating']}) — **Cluster #{row['kmeans_tuned_cluster']}**\n\n{row['description']}")

        sim_scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
        top_indices = sim_scores.argsort()[::-1][1:num_recs + 1]

        recs = df.iloc[top_indices][['title', 'type', 'primary_country', 'rating', 'listed_in', 'description']].copy()
        recs['Match Score (%)'] = (sim_scores[top_indices] * 100).round(1)
        st.dataframe(recs, use_container_width=True)

# ---------------- PAGE 3: LIVE CLUSTER PREDICTOR + GEMINI AI ----------------
elif page == "🧠 Live Plot Cluster Predictor + Gemini AI":
    st.title("🧠 Predict Cluster & AI Content Strategy")
    plot_input = st.text_area("Enter a new Movie/Show plot, genre & country:",
                              "A gripping crime thriller set in Mumbai where a detective investigates a series of mysterious cyber heists.")

    if st.button("Predict Cluster"):
        cleaned = clean_input_text(plot_input)
        vec = svd.transform(tfidf.transform([cleaned]))
        pred_cluster = int(kmeans.predict(vec)[0])

        st.success(f"Predicted Segment: **Cluster #{pred_cluster}**")
        similar_in_cluster = df[df['kmeans_tuned_cluster'] == pred_cluster][['title', 'type', 'rating', 'listed_in', 'description']].head(5)
        st.write("**Top Existing Titles in this Cluster:**")
        st.dataframe(similar_in_cluster, use_container_width=True)

        # Gemini API Integration for Business/Marketing Pitch
        if api_key:
            try:
                client = genai.Client(api_key=api_key)
                prompt = (
                    f"A new Netflix title has this plot: '{plot_input}'. "
                    f"Our K-Means ML model placed it in Cluster #{pred_cluster} alongside titles like "
                    f"{', '.join(similar_in_cluster['title'].tolist())}. "
                    f"Give a short 3-bullet target audience & marketing strategy for Netflix."
                )
                response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
                st.markdown("### 🤖 Gemini AI Marketing & Audience Strategy")
                st.write(response.text)
            except Exception as e:
                st.warning(f"Gemini API Error: {e}")
        else:
            st.caption("Tip: Enter your Gemini API Key in the left sidebar to generate AI marketing insights for this cluster.")