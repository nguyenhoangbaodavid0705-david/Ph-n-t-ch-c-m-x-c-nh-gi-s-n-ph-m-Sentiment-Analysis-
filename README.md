# Phân tích cảm xúc đánh giá sản phẩm

Ứng dụng phân loại cảm xúc từ đánh giá bằng ngôn ngữ tự nhiên bằng Python. Dự án sử dụng TF-IDF để biểu diễn văn bản và Logistic Regression để dự đoán nhãn cảm xúc, đồng thời cung cấp giao diện Streamlit để thử nghiệm trực tiếp.

## Chức năng

- Phân tích cảm xúc cho từng bình luận.
- Phân tích cảm xúc hàng loạt từ file CSV.
- Hiển thị xác suất của từng nhãn.
- Tải kết quả dự đoán dưới dạng CSV.
- Huấn luyện lại mô hình từ dữ liệu có sẵn.

## Cấu trúc thư mục

```text
.
├── app/
│   └── app.py
├── data/
│   └── dulieu_huanluyen.csv
├── models/
├── notebooks/
├── src/
│   └── train.py
├── requirements.txt
└── README.md
```

## Yêu cầu môi trường

- Python 3.9 trở lên
- pip

## Cài đặt

Mở terminal tại thư mục gốc của dự án, sau đó cài các thư viện cần thiết:

```powershell
python -m pip install -r requirements.txt
```

## Dữ liệu huấn luyện

File dữ liệu mặc định nằm tại `data/dulieu_huanluyen.csv`. File dữ liệu cần có ít nhất hai cột:

- Cột bình luận: `comments`
- Cột nhãn cảm xúc: `flag`

Script huấn luyện cũng hỗ trợ tên cột phổ biến như `comment`, `text`, `review`, `content`, `label`, `sentiment` hoặc `rating`.

## Huấn luyện mô hình

Chạy lệnh sau từ thư mục gốc:

```powershell
python src/train.py
```

Kết quả huấn luyện được lưu tại:

- `models/tfidf_vectorizer.pkl`
- `models/sentiment_model.pkl`

Mô hình hiện tại đạt khoảng:

- Accuracy: `77.57%`
- Macro F1-score: `77.80%`

## Chạy ứng dụng

Khởi động giao diện Streamlit:

```powershell
python -m streamlit run app/app.py
```

Mở địa chỉ hiển thị trong terminal, thường là `http://localhost:8501`.

## Dự đoán hàng loạt

1. Chọn tab **Dự đoán hàng loạt (CSV)**.
2. Tải lên file CSV.
3. Chọn cột chứa nội dung đánh giá.
4. Nhấn **Chạy dự đoán cho file**.
5. Xem kết quả và tải file CSV đã thêm cột `predicted_sentiment`.

## Ghi chú

- Chạy lại script huấn luyện khi thay đổi dữ liệu.
- Giữ nguyên hai file mô hình trong thư mục `models/` để ứng dụng có thể tải và dự đoán.
