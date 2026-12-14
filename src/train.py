from pathlib import Path
import re
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split


def clean_text(text: str) -> str:
    """Làm sạch cơ bản bình luận tiếng Việt."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # Xóa URL và thẻ HTML nếu có
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    # Chuẩn hóa một số từ viết tắt phổ biến
    teencode_map = {
        r"\bko\b|\bk\b|\bkh\b": "không",
        r"\bdc\b|\bđc\b": "được",
        r"\bsp\b": "sản phẩm",
        r"\bshop\b": "cửa hàng",
        r"\bok\b|\bokela\b": "tốt",
    }
    for pattern, replacement in teencode_map.items():
        text = re.sub(pattern, replacement, text)
    # Giữ lại chữ cái, số và khoảng trắng; gom nhiều khoảng trắng thành 1
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    # 1. Đường dẫn dữ liệu và thư mục lưu mô hình
    data_path = Path("data/dulieu_huanluyen.csv")
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)

    # 2. Đọc dữ liệu
    df = pd.read_csv(data_path)
    print("Các cột hiện có:", df.columns.tolist())
    print("Số dòng ban đầu:", len(df))

    # Đổi tên cột bên dưới cho khớp với file CSV của bạn (ví dụ: 'comment', 'text', 'label', 'sentiment')
    text_col = "text"
    label_col = "label"

    # Loại bỏ dòng thiếu dữ liệu và bình luận rỗng sau khi làm sạch
    df = df.dropna(subset=[text_col, label_col]).copy()
    df["clean_text"] = df[text_col].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0]
    print("Số dòng sau khi làm sạch:", len(df))

    # 3. Chia tập train / test (80% / 20%, giữ cân bằng nhãn bằng stratify)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df["clean_text"],
        df[label_col],
        test_size=0.2,
        random_state=42,
        stratify=df[label_col],
    )

    # 4. Biến đổi văn bản sang vector bằng TF-IDF (1-gram và 2-gram)
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(X_train_raw)
    X_test = vectorizer.transform(X_test_raw)

    # 5. Huấn luyện mô hình Logistic Regression
    model = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
    model.fit(X_train, y_train)

    # 6. Đánh giá trên tập test
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    print(f"\nAccuracy: {acc:.4f}")
    print(f"Macro F1-score: {macro_f1:.4f}")
    print("\nBáo cáo chi tiết từng nhãn:")
    print(classification_report(y_test, y_pred))

    # 7. Lưu vectorizer và mô hình để dùng lại cho dự đoán
    joblib.dump(vectorizer, models_dir / "tfidf_vectorizer.pkl")
    joblib.dump(model, models_dir / "sentiment_model.pkl")
    print(f"\nĐã lưu mô hình tại thư mục: {models_dir.resolve()}")


if __name__ == "__main__":
    main()