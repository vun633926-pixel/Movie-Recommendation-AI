# Hệ thống gợi ý phim sử dụng trí tuệ nhân tạo

Ứng dụng web minh họa ba phương pháp gợi ý phim trên bộ dữ liệu **MovieLens 100K**:

1. **Popularity Baseline** – xếp hạng phim theo điểm đánh giá trung bình có điều chỉnh độ tin cậy.
2. **Item-Based Collaborative Filtering** – tìm các phim tương tự dựa trên hành vi đánh giá của người dùng.
3. **Matrix Factorization (SVD)** – phân rã ma trận người dùng–phim để dự đoán mức độ yêu thích.

Ứng dụng được xây dựng bằng Python và Streamlit. Đây là phiên bản triển khai mới trong repository; kết quả phụ thuộc dữ liệu MovieLens được tải về khi chạy.

## 1. Cấu trúc thư mục

```
Movie-Recommendation-AI/
├── app.py                 # Giao diện Streamlit
├── recommender.py         # Ba thuật toán gợi ý
├── data_loader.py         # Tải và đọc MovieLens 100K
├── requirements.txt       # Thư viện cần cài
├── .gitignore
└── README.md
```

Dữ liệu MovieLens không được commit vào repository. Chương trình tự tải bộ MovieLens 100K từ GroupLens vào thư mục `data/` ở lần chạy đầu tiên.

## 2. Yêu cầu

- Python 3.9 trở lên
- Kết nối Internet ở lần đầu để tải dữ liệu
- Visual Studio Code hoặc terminal

## 3. Cài đặt và chạy

Mở terminal tại thư mục dự án, sau đó thực hiện:

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Cài thư viện:
```bash
pip install -r requirements.txt
```

Chạy ứng dụng:
```bash
streamlit run app.py
```

Trình duyệt sẽ mở giao diện Streamlit. Chọn User ID, thuật toán, số lượng phim muốn gợi ý và nhấn nút **Tạo gợi ý**.

## 4. Mô tả thuật toán

### 4.1 Popularity Baseline
Tính điểm phổ biến có điều chỉnh bằng công thức Bayesian weighted rating:

`WR = (v / (v + m)) × R + (m / (v + m)) × C`

Trong đó:
- `R`: điểm trung bình của phim.
- `v`: số lượt đánh giá của phim.
- `C`: điểm trung bình toàn bộ dữ liệu.
- `m`: ngưỡng số lượt đánh giá tối thiểu (dùng phân vị 60%).

Cách tính này hạn chế việc phim chỉ có một vài lượt đánh giá cao đứng đầu bảng.

### 4.2 Item-Based Collaborative Filtering
Xây dựng ma trận user–item, tính độ tương đồng cosine giữa các phim. Điểm dự đoán cho phim chưa xem được tính từ các phim người dùng đã đánh giá, có trọng số theo độ tương đồng.

### 4.3 Matrix Factorization (SVD)
Phân rã ma trận đánh giá thưa thành các nhân tố tiềm ẩn của người dùng và phim bằng Truncated SVD. Tích hai ma trận nhân tố tạo ra điểm dự đoán cho các cặp user–movie.

## 5. Dữ liệu

MovieLens 100K do GroupLens Research phát hành: 100.000 lượt đánh giá, 943 người dùng và 1.682 phim. Dữ liệu được tải tự động từ:
https://grouplens.org/datasets/movielens/100k/

## 6. Lưu ý khi đánh giá

- Điểm hiển thị của hai thuật toán lọc cộng tác là điểm dự đoán, không phải điểm đánh giá thực tế.
- Các phim người dùng đã đánh giá được loại khỏi danh sách gợi ý.
- Đây là ứng dụng minh họa phục vụ học tập; chưa phải hệ thống triển khai thương mại.
- Muốn báo cáo kết quả định lượng (RMSE, MAE, Precision@K, Recall@K), cần thực hiện đánh giá trên tập train/test riêng. Không nên tự ghi số liệu khi chưa chạy thí nghiệm.

## 7. Nguồn tham khảo

- Harper, F. M. & Konstan, J. A. (2015). The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems*.
- GroupLens Research: https://grouplens.org/datasets/movielens/100k/
- scikit-learn documentation: https://scikit-learn.org/
- Streamlit documentation: https://docs.streamlit.io/

## 8. Tác giả

Đồ án học phần Trí tuệ nhân tạo – đề tài Hệ thống gợi ý phim.
