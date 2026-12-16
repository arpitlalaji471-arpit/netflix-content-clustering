# 🎬 Netflix Movies and TV Shows Clustering

End-to-end unsupervised machine learning project clustering Netflix movies and TV shows using NLP (TF-IDF, Bag-of-Words) and Exploratory Data Analysis (EDA), deployed as an interactive Streamlit web app with Gemini API integration.

---

## 📌 Project Overview
This project analyzes the Netflix catalog to discover hidden patterns across genres, descriptions, cast, directors, and countries. Using Natural Language Processing (NLP) and K-Means clustering, similar titles are grouped into distinct content clusters, powering an interactive recommendation and exploration web application.

## 🛠️ Tech Stack
- **Language:** Python
- **Data Analysis & Visualization:** Pandas, NumPy, Matplotlib, Seaborn
- **Machine Learning & NLP:** Scikit-learn (TF-IDF Vectorizer, Truncated SVD, K-Means Clustering)
- **Web App & Gen AI:** Streamlit, Google Gemini API

## 📂 Repository Structure
- `app.py` — Interactive Streamlit web application with Gemini AI integration
- `Unsupervised_ML_Netflix_Movies_and_TV_Shows_Clustering.ipynb` — Complete EDA, preprocessing, NLP vectorization, and K-Means clustering notebook
- `netflix_clustered_data.csv` — Processed dataset with assigned cluster labels
- `kmeans_netflix_model.pkl` — Trained K-Means clustering model
- `tfidf_vectorizer.pkl` — Fitted TF-IDF vectorizer
- `svd_reducer.pkl` — Fitted Truncated SVD dimensionality reduction model
- `requirements.txt` — Python dependencies required to run the project

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/arpitlalaji471-arpit/netflix-content-clustering.git](https://github.com/arpitlalaji471-arpit/netflix-content-clustering.git)
   cd netflix-content-clustering
