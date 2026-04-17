import streamlit as st
import pandas as pd
import subprocess
import os
from PIL import Image

# 1. CẤU HÌNH TRANG
st.set_page_config(page_title="F1 Predictor AI", page_icon="🏎️", layout="wide")
st.title("🏎️ AI DỰ ĐOÁN NHÀ VÔ ĐỊCH F1 (1990 - 2023)")
st.markdown("---")

# 2. TẠO MENU THANH BÊN (SIDEBAR)
st.sidebar.header("🕹️ Bảng điều khiển")
menu = st.sidebar.radio(
    "Chọn chức năng:",
    ("1. Chạy AI (Huấn luyện lại)", "2. Bảng xếp hạng 2023", "3. Khám phá & Insight")
)

# 3. CHỨC NĂNG 1: CHẠY LẠI MÔ HÌNH (TRIGGER PIPELINE)
if menu == "1. Chạy AI (Huấn luyện lại)":
    st.header("⚙️ Huấn luyện lại Cỗ máy AI")
    st.write("Bấm nút bên dưới để ép máy tính đọc lại dữ liệu, huấn luyện 3 thuật toán và đưa ra dự đoán mới nhất.")
    
    if st.button("🚀 Kích hoạt toàn bộ quy trình", type="primary"):
        with st.spinner('Đang chạy dữ liệu, vui lòng đợi trong giây lát...'):
            try:
                # Gọi file run_all.py mà chúng ta đã tạo ở bước trước
                result = subprocess.run(["python", "run_all.py"], capture_output=True, text=True)
                if result.returncode == 0:
                    st.success("🎉 Hoàn tất! Hệ thống đã dự đoán xong. Hãy sang các tab bên cạnh để xem kết quả.")
                else:
                    st.error("❌ Có lỗi xảy ra trong quá trình chạy.")
                    st.code(result.stderr)
            except Exception as e:
                st.error(f"Lỗi hệ thống: {e}")

# 4. CHỨC NĂNG 2: XEM KẾT QUẢ DỰ ĐOÁN (DATAFRAME)
elif menu == "2. Bảng xếp hạng 2023":
    st.header("🏆 Dự đoán Nhà Vô Địch 2023")
    
    file_path = "outputs/predictions_2023.csv"
    
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        # Format lại cột xác suất thành dạng % cho đẹp
        df['ensemble_probability'] = (df['ensemble_probability'] * 100).round(2).astype(str) + '%'
        
        # ĐÃ SỬA LỖI Ở ĐÂY: Chỉ lấy cột Tên và Cột Xác suất
        df_display = df[['driver_name', 'ensemble_probability']].head(10)
        df_display.columns = ['Tên Tay Đua', 'Tỉ lệ Vô địch (AI Đoán)']
        
        st.dataframe(df_display, use_container_width=True)
        
        st.info("💡 Insight: Sự áp đảo của vị trí số 1 phản ánh đúng độ chính xác của mô hình khi chấm Verstappen vô địch.")
    else:
        st.warning("⚠️ Chưa có dữ liệu dự đoán! Hãy quay lại Tab 1 để 'Kích hoạt' quy trình trước.")

# 5. CHỨC NĂNG 3: XEM BIỂU ĐỒ (VISUALIZATION)
elif menu == "3. Khám phá & Insight":
    st.header("📊 Phân tích Chuyên sâu từ AI")
    
    # Chia trang thành 2 cột
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("1. Yếu tố Quyết định Vô Địch")
        img_path = "outputs/rf_feature_importances.png"
        if os.path.exists(img_path):
            st.image(Image.open(img_path), use_container_width=True)
            st.caption("Chiến thắng chặng (Wins) luôn là yếu tố quan trọng nhất.")
        else:
            st.warning("Chưa tìm thấy biểu đồ. Hãy chạy AI trước.")
            
    with col2:
        st.subheader("2. Tầm quan trọng của Vị trí Xuất phát")
        img_path2 = "outputs/grid_vs_finishing_position.png"
        if os.path.exists(img_path2):
            st.image(Image.open(img_path2), use_container_width=True)
            st.caption("Mối tương quan tuyến tính: Xuất phát càng tốt, về đích càng cao.")
            
    st.markdown("---")
    st.subheader("3. Các đội đua mạnh nhất Kỷ nguyên Hiện đại")
    img_path3 = "outputs/top5_constructors_podiums.png"
    if os.path.exists(img_path3):
        st.image(Image.open(img_path3), use_container_width=True)