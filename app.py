import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from textblob import TextBlob
import joblib
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report

# ==============================
# 🔹 Setup
# ==============================
st.set_page_config(page_title="Analisis Ulasan Sociolla", layout="wide")
st.title("📊 Analisis Ulasan Pengguna Sociolla (Google Play Store)")

# ==============================
# 🔹 Load Dataset
# ==============================
default_file = "soco_app_reviews.csv"

if os.path.exists(default_file):
    df = pd.read_csv(default_file)
    st.sidebar.success("Dataset Sociolla berhasil dimuat otomatis ✅")
else:
    uploaded_file = st.sidebar.file_uploader("📂 Upload Dataset (CSV/Excel)", type=["csv", "xlsx"])
    if uploaded_file is not None:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
    else:
        df = None

# ==============================
# 🔹 File Model
# ==============================
vectorizer_file = "tfidf_vectorizer.pkl"
nb_model_file = "naive_bayes_model.pkl"
svm_model_file = "svm_model.pkl"

# ==============================
# 🔹 Training Model
# ==============================
def train_and_save_models(df, text_column="content"):
    # Mapping score → label
    def map_score_to_label(score):
        if score <= 2:
            return "Negative"
        elif score == 3:
            return "Neutral"
        else:
            return "Positive"

    df["label"] = df["score"].apply(map_score_to_label)

    # TF-IDF
    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(df[text_column].astype(str))
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Naive Bayes
    nb_model = MultinomialNB()
    nb_model.fit(X_train, y_train)
    print("NB Report:\n", classification_report(y_test, nb_model.predict(X_test)))

    # SVM
    svm_model = LinearSVC()
    svm_model.fit(X_train, y_train)
    print("SVM Report:\n", classification_report(y_test, svm_model.predict(X_test)))

    # Save
    joblib.dump(vectorizer, vectorizer_file)
    joblib.dump(nb_model, nb_model_file)
    joblib.dump(svm_model, svm_model_file)
    print("✅ Model & vectorizer berhasil disimpan ulang!")

# ==============================
# 🔹 Load Models (dengan pengecekan fitur)
# ==============================
def load_models(df, text_column="content"):
    try:
        vectorizer = joblib.load(vectorizer_file)
        svm = joblib.load(svm_model_file)
        nb_model = joblib.load(nb_model_file)

        # Cek konsistensi jumlah fitur
        sample_X = vectorizer.transform(df[text_column].astype(str).head(1))

        # ✅ Cek ke SVM
        if sample_X.shape[1] != svm.coef_.shape[1]:
            raise ValueError("Mismatch fitur SVM & Vectorizer")

        # ✅ Cek ke Naive Bayes
        if sample_X.shape[1] != nb_model.feature_log_prob_.shape[1]:
            raise ValueError("Mismatch fitur NB & Vectorizer")

        return vectorizer, svm, nb_model

    except Exception as e:
        st.warning(f"⚠️ Model lama tidak cocok: {e}. Retraining...")
        train_and_save_models(df, text_column)
        return load_models(df, text_column)

# ==============================
# 🔹 Analisis Data
# ==============================
if df is not None:
    st.subheader("🔎 Data Preview")
    st.dataframe(df.head())

    # Pilih kolom teks
    text_column = st.sidebar.selectbox("Pilih kolom ulasan", df.columns)

    # Preview isi ulasan
    st.subheader("📝 Contoh Ulasan")
    st.write(df[text_column].dropna().astype(str).head(10))

    # Analisis panjang teks
    df["panjang_ulasan"] = df[text_column].astype(str).apply(len)
    st.subheader("📏 Statistik Panjang Ulasan")
    st.write(df["panjang_ulasan"].describe())

    # ==============================
    # 🔹 WordCloud
    # ==============================
    st.subheader("☁️ WordCloud Ulasan")

    all_text_list = df[text_column].dropna().astype(str).tolist()
    all_text_list = [t.strip() for t in all_text_list if t.strip().lower() not in ["", "nan", "none"]]

    if len(all_text_list) > 0:
        all_text = " ".join(all_text_list)
        wc = WordCloud(width=800, height=400, background_color="white").generate(all_text)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        st.pyplot(fig)
    else:
        st.warning("⚠️ Tidak ada kata yang valid untuk dibuat WordCloud.")

    # ==============================
    # 🔹 Analisis Sentimen dengan TextBlob
    # ==============================
    st.subheader("📝 Analisis Sentimen (TextBlob)")

    df["sentiment_score"] = df[text_column].astype(str).apply(lambda x: TextBlob(x).sentiment.polarity)
    df["sentiment"] = df["sentiment_score"].apply(
        lambda x: "Positive" if x > 0 else ("Negative" if x < 0 else "Neutral")
    )

    col1, col2 = st.columns(2)
    with col1:
        st.write("Distribusi Sentimen (TextBlob)")
        fig, ax = plt.subplots()
        sns.countplot(x="sentiment", data=df, ax=ax)
        st.pyplot(fig)

    with col2:
        st.write("Contoh Hasil Analisis (TextBlob)")
        st.dataframe(df[[text_column, "sentiment_score", "sentiment"]].head(10))

    # ==============================
    # 🔹 Analisis Sentimen dengan Machine Learning
    # ==============================
    st.subheader("🤖 Analisis Sentimen (Machine Learning Models)")

    try:
        vectorizer, svm, nb_model = load_models(df, text_column)

        model_col1, model_col2 = st.columns(2)

        # --- SVM ---
        with model_col1:
            st.write("⚡ Analisis Sentimen (SVM)")
            df["svm_pred"] = svm.predict(vectorizer.transform(df[text_column].astype(str)))

            fig, ax = plt.subplots()
            sns.countplot(x="svm_pred", data=df, ax=ax)
            st.pyplot(fig)

            st.dataframe(df[[text_column, "svm_pred"]].head(10))

        # --- Naive Bayes ---
        with model_col2:
            st.write("🤖 Analisis Sentimen (Naive Bayes)")
            df["nb_pred"] = nb_model.predict(vectorizer.transform(df[text_column].astype(str)))

            fig, ax = plt.subplots()
            sns.countplot(x="nb_pred", data=df, ax=ax)
            st.pyplot(fig)

            st.dataframe(df[[text_column, "nb_pred"]].head(10))

    except Exception as e:
        st.error(f"❌ Gagal load model: {e}")