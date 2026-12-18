"""Streamlit interface for the movie recommendation project."""
import streamlit as st
from data_loader import load_data
from recommender import MovieRecommender

st.set_page_config(page_title="Movie Recommendation AI", page_icon="🎬", layout="wide")

st.title("🎬 Hệ thống gợi ý phim")
st.caption("Đồ án học phần Trí tuệ nhân tạo · MovieLens 100K")

@st.cache_data(show_spinner="Đang tải và đọc dữ liệu MovieLens 100K...")
def get_data():
    return load_data()

@st.cache_resource(show_spinner="Đang huấn luyện các mô hình gợi ý...")
def get_recommender(ratings, movies):
    return MovieRecommender(ratings, movies)

try:
    ratings, movies = get_data()
    model = get_recommender(ratings, movies)
except Exception as exc:
    st.error(f"Không thể khởi tạo dữ liệu hoặc mô hình: {exc}")
    st.info("Hãy kiểm tra kết nối Internet và thử chạy lại ứng dụng.")
    st.stop()

with st.sidebar:
    st.header("Thiết lập gợi ý")
    user_ids = sorted(ratings.user_id.unique().tolist())
    selected_user = st.selectbox("Chọn User ID", user_ids)
    method = st.selectbox(
        "Thuật toán",
        [
            "Popularity Baseline",
            "Item-Based Collaborative Filtering",
            "Matrix Factorization (SVD)",
        ],
    )
    top_k = st.slider("Số phim muốn gợi ý", min_value=5, max_value=20, value=10)
    run = st.button("✨ Tạo gợi ý", type="primary", use_container_width=True)

col1, col2, col3 = st.columns(3)
col1.metric("Người dùng", f"{ratings.user_id.nunique():,}")
col2.metric("Bộ phim", f"{movies.movie_id.nunique():,}")
col3.metric("Lượt đánh giá", f"{len(ratings):,}")

st.subheader("Kết quả đề xuất")
st.write(
    f"Người dùng đang chọn: **{selected_user}** · "
    f"Phương pháp: **{method}**"
)
if run or "recommendations" not in st.session_state:
    try:
        st.session_state.recommendations = model.recommend(
            selected_user, method=method, top_k=top_k
        )
        st.session_state.last_user = selected_user
        st.session_state.last_method = method
    except Exception as exc:
        st.error(f"Không tạo được gợi ý: {exc}")

if "recommendations" in st.session_state:
    result = st.session_state.recommendations
    if result.empty:
        st.warning("Không tìm thấy phim phù hợp để gợi ý.")
    else:
        display = result.rename(columns={
            "rank": "Thứ hạng",
            "movie_id": "Movie ID",
            "title": "Tên phim",
            "release_date": "Ngày phát hành",
            "genres": "Thể loại",
            "score": "Điểm dự đoán / xếp hạng",
        })
        st.dataframe(display, use_container_width=True, hide_index=True)
        st.download_button(
            "Tải kết quả CSV",
            data=display.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"recommendations_user_{selected_user}.csv",
            mime="text/csv",
        )

st.divider()
st.subheader("Giới thiệu các phương pháp")
with st.expander("1. Popularity Baseline"):
    st.write("Xếp hạng phim dựa trên điểm trung bình có điều chỉnh theo số lượt đánh giá.")
with st.expander("2. Item-Based Collaborative Filtering"):
    st.write("Tính độ tương đồng giữa các phim từ ma trận đánh giá; dự đoán sở thích dựa trên những phim người dùng đã đánh giá.")
with st.expander("3. Matrix Factorization (SVD)"):
    st.write("Phân rã ma trận user–item thành các nhân tố tiềm ẩn và sử dụng chúng để ước lượng điểm cho phim chưa xem.")

st.caption("Dữ liệu: MovieLens 100K · GroupLens Research. Ứng dụng phục vụ mục đích học tập.")
