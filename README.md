# 🎬 Netflix Movies & TV Shows Clustering & AI Content Recommender

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://netflix-content-clustering-darmdf5domplajkttd8hq7.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Clustering%20%7C%20NLP-orange.svg)
![Gemini API](https://img.shields.io/badge/Google%20Gemini-GenAI%20Insights-purple.svg)

🌐 **Live Web App:** [Open Netflix Content Clustering App](https://netflix-content-clustering-darmdf5domplajkttd8hq7.streamlit.app/)

## 📌 Project Overview
This capstone project analyzes **7,787 titles** (5,377 Movies and 2,410 TV Shows) from Netflix's catalog to uncover regional content strategies, audience maturity trends, and Netflix's strategic pivot toward episodic TV series. Beyond Exploratory Data Analysis (EDA) and statistical hypothesis testing, the project implements an end-to-end **Unsupervised NLP Clustering & Content-Based Recommendation System** deployed via **Streamlit** and enhanced with **Google Gemini AI** for automated marketing and audience insights.

---

## 🎯 Business Problem
1. **Content Acquisition & Regional Strategy:** Identifying how format (`Movie` vs. `TV Show`) and maturity ratings (`TV-MA`, `TV-14`, `PG`) differ across key markets like the United States, India, the UK, Japan, and South Korea.
2. **Choice Overload & Cold-Start Discovery:** Grouping semantically similar titles using metadata (`description`, `listed_in`, `cast`, `director`, `rating`, `country`) without relying on historical user watch logs.

---

## 📊 Key Exploratory & Statistical Insights
- **Catalog Split:** Movies account for **69.1%** of the catalog, while TV Shows make up **30.9%**.
- **Post-2018 TV Show Acceleration:** Chi-Square hypothesis testing ($p < 0.05$) confirmed a statistically significant increase in TV Show additions from 2018 onward to drive recurring subscriber engagement.
- **Regional Localization:** The **United States (2,877)** and **India (956)** lead total volume. India is heavily movie-centric (~92%) and skewed toward `TV-14` ratings, whereas South Korea and Japan specialize in episodic TV series, and the US/UK skew toward `TV-MA`.
- **Faster Turnaround for TV Shows:** Mann-Whitney U testing ($p < 0.05$) confirmed TV Shows have significantly newer release years (median 2018) and shorter addition lag (0–1 year) compared to Movies.

---

## ⚙️ Machine Learning & NLP Architecture
1. **Data Wrangling:** Imputed high-null text fields (`director`, `cast`, `country`) with `'Unknown'` to preserve plot descriptions; removed <0.22% rows missing `date_added` or `rating`.
2. **NLP Preprocessing:** Contraction expansion, lowercasing, punctuation/URL/digit removal, stopword filtering, domain phrase standardization, and **WordNet Lemmatization**.
3. **Vectorization & Dimensionality Reduction:** **TF-IDF Vectorizer** (5,000 n-gram features, L2-normalized) compressed via **TruncatedSVD (LSA)** into 100 dense semantic components.
4. **Clustering Models Evaluated:**
   - **K-Means Clustering (`k=6`, `init='k-means++'`)** — *Selected Production Model* (100% catalog coverage, linear $O(n)$ scalability, interpretable micro-genres).
   - **Agglomerative Hierarchical Clustering (`linkage='ward'`, `k=6`)**.
   - **DBSCAN (`metric='cosine'`, `eps=0.65`)** — useful for dense niche pockets, but leaves high-variance plots unassigned as `-1` noise.

---

## 🚀 Interactive Web App Features (Streamlit + Gemini AI)
- **📊 Executive EDA Dashboard:** Interactive Plotly visualizations tracking catalog growth and cluster distribution.
- **🎯 Similar Content Recommender:** Cosine-similarity engine returning top matching movies/shows with match percentages.
- **🧠 Live Plot Cluster Predictor + Gemini AI:** Classifies any new movie/show synopsis into its K-Means cluster in real time and optionally calls **Gemini 2.5 Flash** to generate a target-audience and marketing strategy.

---

## 📂 Repository Structure
```text
├── NETFLIX_Movies_and_TV_Shows_Clustering.ipynb   # Full EDA, Hypothesis Testing & ML Notebook
├── app.py                                         # Streamlit + Gemini AI Web Application
├── requirements.txt                               # Python Dependencies
├── netflix_clustered_data.csv                     # Processed Catalog with Cluster Assignments
├── tfidf_vectorizer.pkl                           # Serialized TF-IDF Vectorizer
├── svd_reducer.pkl                                # Serialized TruncatedSVD Transformer
└── kmeans_netflix_model.pkl                       # Serialized Tuned K-Means Model
```

---

## 🛠️ Run Locally
```bash
git clone [https://github.com/arpitlalaji471-arpit/netflix-content-clustering.git](https://github.com/arpitlalaji471-arpit/netflix-content-clustering.git)
cd netflix-content-clustering
pip install -r requirements.txt
streamlit run app.py
```
```
