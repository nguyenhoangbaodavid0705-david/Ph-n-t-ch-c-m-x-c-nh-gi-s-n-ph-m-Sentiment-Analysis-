from pathlib import Path
import re
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Phân tích cảm xúc đánh giá sản phẩm",
    page_icon="💬",
    layout="centered",
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_model.pkl"
VECTORIZER_PATH = PROJECT_ROOT / "models" / "tfidf_vectorizer.pkl"

TEENCODE_MAP = {
    r"\bko\b|\bk\b|\bkh\b": "không",
    r"\bdc\b|\bđc\b": "được",
    r"\bsp\b": "sản phẩm",
    r"\bshop\b": "cửa hàng",
    r"\bok\b|\bokela\b": "tốt",
}


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    for pattern, repl in TEENCODE_MAP.items():
        text = re.sub(pattern, repl, text)
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        return None, None
    vectorizer = joblib.load(VECTORIZER_PATH)
    model = joblib.load(MODEL_PATH)
    return vectorizer, model


vectorizer, model = load_artifacts()

st.title("💬 Phân tích cảm xúc đánh giá sản phẩm")
st.write("Nhập bình luận sản phẩm hoặc tải file CSV để dự đoán sắc thái cảm xúc.")

if vectorizer is None or model is None:
    st.warning(
        "Chưa tìm thấy file mô hình trong thư mục `models/`. "
        "Hãy huấn luyện và lưu `tfidf_vectorizer.pkl` cùng `sentiment_model.pkl` trước khi chạy dự đoán."
    )
    st.stop()

tab1, tab2 = st.tabs(["Dự đoán từng bình luận", "Dự đoán hàng loạt (CSV)"])

with tab1:
    sample_examples = [
        "Giao hàng nhanh, đóng gói chắc chắn, sản phẩm dùng rất ok",
        "Hàng kém chất lượng, nhắn tin shop ko rep",
        "Hàng nhận đúng mô tả, dùng tạm ổn so với giá tiền",
    ]
    selected_sample = st.selectbox("Chọn nhanh câu mẫu (tùy chọn):", [""] + sample_examples)

    review_input = st.text_area(
        "Nội dung đánh giá sản phẩm:",
        value=selected_sample,
        height=120,
        placeholder="Ví dụ: Sản phẩm dùng rất tốt, giao hàng nhanh...",
    )

    if st.button("Phân tích cảm xúc", type="primary"):
        cleaned = clean_text(review_input)
        if not cleaned:
            st.error("Vui lòng nhập nội dung bình luận hợp lệ.")
        else:
            features = vectorizer.transform([cleaned])
            pred_label = model.predict(features)[0]
            st.success(f"Kết quả dự đoán: **{pred_label}**")
            st.caption(f"Văn bản sau tiền xử lý: `{cleaned}`")

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(features)[0]
                prob_df = pd.DataFrame({
                    "Nhãn": model.classes_,
                    "Xác suất": probs.round(4),
                }).sort_values("Xác suất", ascending=False)
                st.dataframe(prob_df, use_container_width=True, hide_index=True)

with tab2:
    uploaded_file = st.file_uploader("Tải lên file `.csv`", type=["csv"])
    if uploaded_file is not None:
        df_upload = pd.read_csv(uploaded_file)
        st.write("Xem trước dữ liệu tải lên:", df_upload.head(5))
        text_col = st.selectbox("Chọn cột chứa bình luận:", df_upload.columns.tolist())

        if st.button("Chạy dự đoán cho file"):
            cleaned_series = df_upload[text_col].fillna("").astype(str).apply(clean_text)
            features = vectorizer.transform(cleaned_series)
            df_upload["predicted_sentiment"] = model.predict(features)

            st.success(f"Đã dự đoán xong {len(df_upload)} dòng.")
            st.dataframe(df_upload.head(20), use_container_width=True)

            csv_bytes = df_upload.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="Tải kết quả (.csv)",
                data=csv_bytes,
                file_name="ket_qua_du_doan.csv",
                mime="text/csv",
            )