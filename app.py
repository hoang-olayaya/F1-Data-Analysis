"""
F1 Championship Predictor Pro - Streamlit Dashboard
Inference-only application for predicting F1 championship probabilities.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from pathlib import Path

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="F1 Predictor Pro",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CACHE RESOURCE: LOAD MODEL
# ============================================================================
@st.cache_resource
def load_ensemble_model():
    """Load the pre-trained ensemble model from pickle file."""
    model_path = Path("outputs/f1_ensemble_model.pkl")
    if not model_path.exists():
        return None
    try:
        return joblib.load(model_path)
    except Exception as e:
        st.error(f"Lỗi khi tải mô hình: {str(e)}")
        return None

# ============================================================================
# SIDEBAR CONFIGURATION
# ============================================================================
with st.sidebar:
    st.title("F1 Ensemble Predictor")
    st.markdown(
        """
        ---
        **Kiến trúc Ensemble:**
        
        - **Meta-Learner**: Trung bình xác suất
        - **Component 1**: Logistic Regression (Balanced)
        - **Component 2**: Random Forest (Balanced)
        - **Component 3**: XGBoost (Scale_pos_weight=25.8)
        
        ---
        **Về Ứng dụng:**
        
        Ứng dụng này dự đoán xác suất vô địch Công thức 1 
        dựa trên chỉ số hiệu suất mùa giải của tay đua.
        """
    )

# ============================================================================
# MAIN TITLE
# ============================================================================
st.title("🏎️ F1 CHAMPIONSHIP PREDICTOR PRO")

# ============================================================================
# LOAD MODEL & VALIDATE
# ============================================================================
model_dict = load_ensemble_model()

if model_dict is None:
    st.error(
        "❌ Mô hình không được tìm thấy! "
        "Vui lòng chạy quy trình huấn luyện trước (outputs/f1_ensemble_model.pkl)."
    )
    st.stop()

# Extract model components
lr_model = model_dict.get("lr")
rf_model = model_dict.get("rf")
xgb_model = model_dict.get("xgb")
scaler = model_dict.get("scaler")

# Validate all components exist
if not all([lr_model, rf_model, xgb_model, scaler]):
    st.error("❌ Mô hình bị hỏng hoặc thiếu thành phần!")
    st.stop()

# ============================================================================
# TABS LAYOUT
# ============================================================================
tab1, tab2, tab3 = st.tabs(
    ["📊 Dự báo Kịch bản", "📈 Phân tích kịch bản 2026", "⚙️ Thông số Mô hình"]
)

# ============================================================================
# TAB 1: PREDICTION FORM
# ============================================================================
with tab1:
    st.header("Dự báo Kịch bản")
    st.write(
        "Nhập chỉ số hiệu suất để tính toán xác suất vô địch của tay đua."
    )
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        wins = st.slider("Wins", min_value=0, max_value=24, value=8, step=1)
        avg_grid = st.slider("Avg Grid", min_value=1.0, max_value=20.0, value=6.5, step=0.1)

    with col2:
        podiums = st.slider("Podiums", min_value=0, max_value=24, value=12, step=1)
        age = st.slider("Age", min_value=18, max_value=45, value=28, step=1)

    with col3:
        exp = st.slider("Exp", min_value=0, max_value=20, value=6, step=1)

    st.markdown("---")

    if st.button("🚀 TÍNH TOÁN XÁC SUẤT VÔ ĐỊCH", use_container_width=True, type="primary"):
        with st.spinner("Đang tính toán..."):
            try:
                # ================================================================
                # GIẢI THÍCH CÁC CHỈ SỐ NHẬP VÀO
                # ================================================================
                st.markdown("---")
                with st.expander("📋 Phân tích Chỉ số Nhập vào", expanded=False):
                    st.markdown(f"""
                    **Chỉ số Hiệu suất Mùa giải:**
                    - **Wins ({wins})**: Số lượng chiến thắng - Cho thấy khả năng thi đấu hàng đầu
                    - **Podiums ({podiums})**: Vị trí nhất + nhì + ba - Đánh giá tính ổn định và khả năng thi đấu tốt
                    - **Avg Grid ({avg_grid:.1f})**: Vị trí khởi hành trung bình - Phản ánh khả năng chạy vòng tự do
                    - **Age ({age})**: Tuổi tay đua - Nhân tố trải nghiệm và sức mạnh thể chất
                    - **Experience ({exp})**: Số mùa giải - Tập luyện và sự quen thuộc với môi trường F1
                    """)
                
                # Create input dataframe with correct feature names
                input_data = pd.DataFrame({
                    "wins": [wins],
                    "podiums": [podiums],
                    "avg_grid": [avg_grid],
                    "age": [age],
                    "experience": [exp]
                })

                # Transform using scaler
                input_scaled = scaler.transform(input_data)

                # Get predictions from all 3 models
                lr_proba = lr_model.predict_proba(input_scaled)[0, 1]
                rf_proba = rf_model.predict_proba(input_scaled)[0, 1]
                xgb_proba = xgb_model.predict_proba(input_scaled)[0, 1]

                # Calculate ensemble probability (average)
                ensemble_proba = (lr_proba + rf_proba + xgb_proba) / 3.0
                ensemble_percentage = ensemble_proba * 100
                
                # Calculate component agreement/disagreement
                proba_values = [lr_proba, rf_proba, xgb_proba]
                proba_std = np.std(proba_values)
                proba_max = np.max(proba_values)
                proba_min = np.min(proba_values)

                st.markdown("---")

                # Display result as metric
                st.metric(
                    "Xác suất Vô Địch",
                    f"{ensemble_percentage:.2f}%",
                    delta=None
                )

                # Conditional feedback based on probability
                if ensemble_percentage >= 80:
                    st.success(
                        f"✅ **Ứng cử viên Mạnh Mẽ!** "
                        f"Xác suất vô địch {ensemble_percentage:.2f}% cho thấy tay đua này có hiệu suất xuất sắc. "
                        f"Đặc biệt với Wins={wins} và Podiums={podiums}, tay đua đã chứng tỏ sức mạnh đáng kể."
                    )
                elif ensemble_percentage >= 50:
                    st.warning(
                        f"⚠️ **Ứng cử viên Tiềm năng** - Xác suất {ensemble_percentage:.2f}% "
                        f"cho thấy tay đua có cơ hội tranh giải. "
                        f"Tuy nhiên cần cải thiện thêm (tăng Wins hoặc Podiums) để tăng khả năng vô địch."
                    )
                else:
                    st.error(
                        f"❌ **Xác suất Thấp** ({ensemble_percentage:.2f}%) - "
                        f"Hiện tại, chỉ số này cho thấy tay đua còn cách xa chiếc vương miện. "
                        f"Cần cải thiện đáng kể: tăng chiến thắng, giảm avg_grid (tăng hiệu suất chạy tự do)."
                    )

                # Display component probabilities
                st.divider()
                st.subheader("📊 Chi tiết Dự báo từ các Thành phần")
                
                component_df = pd.DataFrame({
                    "Mô hình": ["Logistic Regression", "Random Forest", "XGBoost", "Ensemble (Trung bình)"],
                    "Xác suất": [
                        f"{lr_proba*100:.2f}%",
                        f"{rf_proba*100:.2f}%",
                        f"{xgb_proba*100:.2f}%",
                        f"{ensemble_percentage:.2f}%"
                    ]
                })
                st.dataframe(component_df, use_container_width=True, hide_index=True)
                
                # ================================================================
                # GIẢI THÍCH PHƯƠNG PHÁP ENSEMBLE
                # ================================================================
                with st.expander("🔍 Tại sao sử dụng Ensemble & Phân tích Sự nhất trí?", expanded=False):
                    agreement_level = "Cao ✅" if proba_std < 0.05 else "Trung bình ⚠️" if proba_std < 0.15 else "Thấp ❌"
                    
                    st.markdown(f"""
                    **Kiến trúc Ensemble Voting:**
                    - **Logistic Regression**: Mô hình tuyến tính - Tốt cho dữ liệu cân bằng, phán đoán bảo thủ
                    - **Random Forest**: Mô hình cây quyết định - Ghi nhận mối quan hệ phi tuyến tính
                    - **XGBoost**: Mô hình tăng cường gradient - Chuyên sâu nhất, bắt được các mô hình phức tạp
                    
                    **Phương pháp Trung bình:**
                    Xác suất cuối cùng = (LR + RF + XGB) / 3
                    
                    **Sự nhất trí giữa các mô hình: {agreement_level}**
                    - Độ lệch chuẩn: {proba_std:.4f} (Càng nhỏ = Càng nhất trí)
                    - Khoảng: {proba_min*100:.2f}% → {proba_max*100:.2f}% (Span: {(proba_max-proba_min)*100:.2f}%)
                    
                    💡 **Khi nào các mô hình khác nhau?**
                    - Nếu độ lệch cao: Các mô hình thấy những khía cạnh khác nhau của dữ liệu
                    - Nếu độ lệch thấp: Các mô hình đồng ý, dự đoán đáng tin cậy hơn
                    """)
                
                # ================================================================
                # PHÂN TÍCH VỀ TẠI SAO TÍNH TOÁN NHƯ VẬY
                # ================================================================
                with st.expander("🎯 Lý do tại sao cụ thể tay đua này có xác suất này?", expanded=False):
                    # Score components
                    win_score = (wins / 24) * 100
                    podium_score = (podiums / 24) * 100
                    grid_score = ((20 - avg_grid) / 19) * 100
                    age_score = ((45 - age) / 27) * 100
                    exp_score = (exp / 20) * 100
                    
                    st.markdown(f"""
                    **Phân tích từng Chỉ số (normalize 0-100):**
                    - **Wins Score**: {win_score:.1f}% - {f"✅ Rất tốt" if win_score >= 70 else f"⚠️ Trung bình" if win_score >= 40 else "❌ Còn thấp"}
                    - **Podiums Score**: {podium_score:.1f}% - {f"✅ Rất tốt" if podium_score >= 70 else f"⚠️ Trung bình" if podium_score >= 40 else "❌ Còn thấp"}
                    - **Grid Position Score**: {grid_score:.1f}% - {f"✅ Rất tốt" if grid_score >= 70 else f"⚠️ Trung bình" if grid_score >= 40 else "❌ Còn thấp"}
                    - **Age Score**: {age_score:.1f}% - {f"✅ Tối ưu" if 40 <= age_score <= 60 else f"⚠️ Chưa tối ưu"}
                    - **Experience Score**: {exp_score:.1f}% - {f"✅ Giàu kinh nghiệm" if exp_score >= 70 else f"⚠️ Kinh nghiệm vừa" if exp_score >= 40 else "❌ Còn ít"}
                    """)
                    
                    # Key insights
                    st.markdown("**🔑 Những Yếu tố Chính tác động tới Xác suất:**")
                    
                    strong_factors = []
                    weak_factors = []
                    
                    if win_score >= 70:
                        strong_factors.append(f"• Chiến thắng ({wins}) - Rất mạnh")
                    elif win_score < 30:
                        weak_factors.append(f"• Chiến thắng ({wins}) - Điểm yếu")
                    
                    if podium_score >= 70:
                        strong_factors.append(f"• Podiums ({podiums}) - Rất ổn định")
                    elif podium_score < 30:
                        weak_factors.append(f"• Podiums ({podiums}) - Cần cải thiện")
                    
                    if grid_score >= 70:
                        strong_factors.append(f"• Vị trí khởi hành ({avg_grid:.1f}) - Tài năng chạy tự do xuất sắc")
                    elif grid_score < 30:
                        weak_factors.append(f"• Vị trí khởi hành ({avg_grid:.1f}) - Cần cải thiện chạy tự do")
                    
                    if strong_factors:
                        for factor in strong_factors:
                            st.markdown(factor + " ✅")
                    
                    if weak_factors:
                        for factor in weak_factors:
                            st.markdown(factor + " ⚠️")
                    
                    if not strong_factors and not weak_factors:
                        st.markdown("• Hệ thống chỉ số cân bằng - Tay đua này là ứng cử viên trung bình")

            except Exception as e:
                st.error(f"❌ Lỗi trong quá trình tính toán: {str(e)}")

# ============================================================================
# TAB 2: 2026 SCENARIOS ANALYSIS
# ============================================================================
with tab2:
    st.header("Phân tích kịch bản 2026")
    st.write(
        "Dưới đây là phân tích xác suất vô địch cho các kịch bản khác nhau trong năm 2026."
    )
    st.markdown("---")

    try:
        scenario_path = Path("outputs/scenario_predictions_2026.csv")
        if scenario_path.exists():
            scenario_df = pd.read_csv(scenario_path)

            # Format probability columns as percentages
            prob_cols = [
                "logistic_probability",
                "random_forest_probability",
                "xgboost_probability",
                "ensemble_probability"
            ]
            
            display_df = scenario_df.copy()
            for col in prob_cols:
                if col in display_df.columns:
                    display_df[col] = (display_df[col] * 100).round(2)

            st.dataframe(
                display_df,
                use_container_width=True,
                height=500,
                column_config={
                    "logistic_probability": st.column_config.NumberColumn(
                        "Logistic %", format="%.2f%%"
                    ),
                    "random_forest_probability": st.column_config.NumberColumn(
                        "Random Forest %", format="%.2f%%"
                    ),
                    "xgboost_probability": st.column_config.NumberColumn(
                        "XGBoost %", format="%.2f%%"
                    ),
                    "ensemble_probability": st.column_config.NumberColumn(
                        "Ensemble %", format="%.2f%%"
                    ),
                }
            )
            
            st.info(
                "💡 Các xác suất được hiển thị dưới dạng phần trăm. "
                "Ensemble là trung bình của 3 mô hình thành phần."
            )
            
            # ================================================================
            # SCENARIO ANALYSIS & COMMENTS
            # ================================================================
            st.markdown("---")
            st.subheader("📋 Phân tích Chi tiết theo Kịch bản")
            
            # Scenario descriptions
            scenario_descriptions = {
                "Scenario A (Dominance)": {
                    "icon": "👑",
                    "title": "Kịch bản A: Thượng phong (Dominance)",
                    "description": """
                    **Đặc trưng**: Một tay đua hoặc đội ngũ vượt trội, chiếm ưu thế hoàn toàn.
                    
                    **Nhân tố dẫn tới**:
                    - Tay đua có **chiến thắng rất cao** (15-24 wins) trong mùa
                    - **Podiums xuất sắc** (18-24 podiums)
                    - **Vị trí khởi hành tốt** (avg_grid: 2.0-3.0)
                    - Kết hợp **hiệu suất ổn định** + **độ tin cậy cao**
                    
                    **Kết luận**:
                    - Có một "vua" rõ ràng cho vương miện 2026
                    - Xác suất vô địch của ứng cử viên hàng đầu: **>90%** ✅
                    - Các đối thủ khác có xác suất thấp (<5%)
                    - **Dự báo**: Chế độ "một người thắng cuộc" - tương tự 2013-2020
                    """,
                    "insight": "💡 Nếu Scenario A xảy ra, thứ tự xếp hạng rất dễ đoán được từ sớm."
                },
                "Scenario B (Parity)": {
                    "icon": "⚖️",
                    "title": "Kịch bản B: Cân bằng (Parity)",
                    "description": """
                    **Đặc trưng**: Nhiều tay đua có khả năng cạnh tranh, kết quả mở.
                    
                    **Nhân tố dẫn tới**:
                    - **Chiến thắng phân tán** (7-14 wins) giữa 3-4 tay đua
                    - **Podiums cơ bản** (10-16 podiums) - không quá cao nhưng đủ
                    - **Vị trí khởi hành trung bình** (avg_grid: 4.0-6.0)
                    - Nhiều tay đua có hiệu suất **gần ngang nhau**
                    
                    **Kết luận**:
                    - Xác suất của 3-4 ứng cử viên hàng đầu: **30-50%** mỗi người
                    - Không có "nhà vô địch rõ ràng"
                    - **Kết quả sẽ quyết định ở cuối mùa** - có thể bất ngờ
                    - **Dự báo**: "Năm cạnh tranh" - tương tự 2007, 2012, 2021
                    """,
                    "insight": "💡 Scenario B tạo ra kịch tính cao, bất định đến tận giây cuối cùng."
                },
                "Scenario C (Chaos)": {
                    "icon": "🌀",
                    "title": "Kịch bản C: Hỗn loạn (Chaos)",
                    "description": """
                    **Đặc trưng**: Nhiều sự bất ngờ, thành tích không ổn định, kết quả không thể đoán.
                    
                    **Nhân tố dẫn tới**:
                    - **Chiến thắng thấp và phân tán** (<8 wins) cho hầu hết tay đua
                    - **Podiums không ổn định** (4-12 podiums) - không có quy luật
                    - **Vị trí khởi hành xấu** (avg_grid: >7.0) - lực F1 yếu hoặc không ổn định
                    - Nhiều **xung đột, tai nạn, hoặc lỗi chiếc xe** (sự phục hồi phỏng đoán)
                    - **Điều kiện thời tiết hoặc luật chơi thay đổi** ảnh hưởng bất thường
                    
                    **Kết luận**:
                    - Xác suất của tất cả ứng cử viên: **10-30%** - rất cân bằng
                    - Không có "ưu tiên rõ ràng"
                    - **Người vô địch có thể là người không ai dự đoán**
                    - **Dự báo**: "Năm đầy bất ngờ" - tương tự 2005, 2012 (Malaysia), 2022 (Abu Dhabi)
                    """,
                    "insight": "💡 Scenario C tạo kịch tính song cũng tạo khó dự báo chính xác."
                }
            }
            
            # Display expanders for each scenario
            col1, col2, col3 = st.columns(3)
            
            with col1:
                with st.expander(scenario_descriptions["Scenario A (Dominance)"]["icon"] + " " + 
                                scenario_descriptions["Scenario A (Dominance)"]["title"], 
                                expanded=False):
                    st.markdown(scenario_descriptions["Scenario A (Dominance)"]["description"])
                    st.info(scenario_descriptions["Scenario A (Dominance)"]["insight"])
            
            with col2:
                with st.expander(scenario_descriptions["Scenario B (Parity)"]["icon"] + " " + 
                                scenario_descriptions["Scenario B (Parity)"]["title"], 
                                expanded=False):
                    st.markdown(scenario_descriptions["Scenario B (Parity)"]["description"])
                    st.info(scenario_descriptions["Scenario B (Parity)"]["insight"])
            
            with col3:
                with st.expander(scenario_descriptions["Scenario C (Chaos)"]["icon"] + " " + 
                                scenario_descriptions["Scenario C (Chaos)"]["title"], 
                                expanded=False):
                    st.markdown(scenario_descriptions["Scenario C (Chaos)"]["description"])
                    st.info(scenario_descriptions["Scenario C (Chaos)"]["insight"])
            
            # ================================================================
            # DETAILED SCENARIO BREAKDOWN
            # ================================================================
            st.markdown("---")
            st.subheader("🔍 Phân tích Xác suất theo Kịch bản")
            
            unique_scenarios = scenario_df["scenario"].unique()
            
            for scenario in unique_scenarios:
                scenario_data = scenario_df[scenario_df["scenario"] == scenario].copy()
                
                # Sort by ensemble probability descending
                scenario_data = scenario_data.sort_values("ensemble_probability", ascending=False)
                
                with st.expander(f"📊 {scenario} - Chi tiết Tay đua", expanded=False):
                    # Create analysis summary
                    top_driver = scenario_data.iloc[0]
                    top_prob = top_driver["ensemble_probability"] * 100
                    
                    st.markdown(f"""
                    **Ứng cử viên hàng đầu**: {top_driver['driver_name']}
                    - **Xác suất vô địch**: {top_prob:.2f}%
                    - **Wins**: {int(top_driver['wins'])} | **Podiums**: {int(top_driver['podiums'])}
                    - **Avg Grid**: {top_driver['avg_grid']:.1f} | **Age**: {int(top_driver['age'])}
                    """)
                    
                    # Display top 5 drivers for this scenario
                    st.markdown("**Top 5 Ứng cử viên:**")
                    top5_display = scenario_data.head(5).copy()
                    top5_display["ensemble_probability"] = (top5_display["ensemble_probability"] * 100).round(2)
                    
                    for idx, (i, row) in enumerate(top5_display.iterrows(), 1):
                        medal = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"][idx-1]
                        st.markdown(
                            f"{medal} **{idx}. {row['driver_name']}** - "
                            f"**{row['ensemble_probability']:.2f}%** "
                            f"(W:{int(row['wins'])} P:{int(row['podiums'])} Grid:{row['avg_grid']:.1f})"
                        )
                    
                    # Scenario-specific commentary
                    if "Dominance" in scenario:
                        st.warning("""
                        ⚠️ **Nhận xét Scenario A:**
                        - Xác suất vô địch của ứng cử viên hàng đầu rất cao (>85%)
                        - Cho thấy một sự thượng phong rõ ràng về hiệu suất
                        - Các đối thủ khác khó có cơ hội bắt kịp
                        """)
                    elif "Parity" in scenario:
                        st.warning("""
                        ⚠️ **Nhận xét Scenario B:**
                        - Xác suất vô địch phân tán đều giữa 3-4 tay đua
                        - Kết quả cuối cùng sẽ phụ thuộc vào chi tiết nhỏ và bất ngờ
                        - Cạnh tranh rất gay gắt đến cuối mùa
                        """)
                    else:  # Chaos
                        st.error("""
                        ⚠️ **Nhận xét Scenario C:**
                        - Xác suất vô địch rất cân bằng, khó dự báo
                        - Có thể có những bất ngờ lớn
                        - Kết quả phụ thuộc vào yếu tố ngoài dự kiến (tai nạn, thay đổi luật, etc.)
                        """)
        else:
            st.warning(
                "⚠️ Tệp dự báo kịch bản chưa được tạo. "
                "Vui lòng chạy quy trình huấn luyện trước."
            )
    except Exception as e:
        st.error(f"❌ Lỗi khi tải dữ liệu kịch bản: {str(e)}")

# ============================================================================
# TAB 3: MODEL SPECIFICATIONS
# ============================================================================
with tab3:
    st.header("Thông số Mô hình")
    st.write(
        "Dưới đây là chi tiết kiến trúc và cấu hình của mô hình Ensemble."
    )
    st.markdown("---")

    st.subheader("Meta-Learner: Trung bình Xác suất")
    st.markdown(
        """
        **Cơ chế**: Xác suất vô địch cuối cùng được tính bằng cách lấy 
        trung bình cộng của xác suất từ 3 mô hình thành phần.
        
        $$P_{ensemble} = \\frac{P_{LR} + P_{RF} + P_{XGB}}{3}$$
        """
    )

    st.divider()

    st.subheader("Component 1: Logistic Regression")
    st.markdown("**Mô tả**: Mô hình baseline tuyến tính với cân bằng lớp.")
    st.code(
        """LogisticRegression(
    class_weight='balanced',
    max_iter=5000,
    solver='lbfgs',
    random_state=42
)""",
        language="python"
    )

    st.divider()

    st.subheader("Component 2: Random Forest")
    st.markdown("**Mô tả**: Mô hình ensemble dựa trên cây quyết định với cân bằng lớp.")
    st.code(
        """RandomForestClassifier(
    n_estimators=500,
    max_depth=None,
    min_samples_split=8,
    min_samples_leaf=3,
    max_features='sqrt',
    class_weight='balanced_subsample',
    random_state=42,
    n_jobs=-1
)""",
        language="python"
    )

    st.divider()

    st.subheader("Component 3: XGBoost")
    st.markdown("**Mô tả**: Mô hình tăng cường gradient với xử lý mất cân bằng lớp.")
    st.code(
        """XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    n_estimators=400,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_lambda=1.0,
    scale_pos_weight=25.818,
    random_state=42,
    n_jobs=-1,
    tree_method='hist'
)""",
        language="python"
    )

    st.divider()

    st.subheader("Input Features")
    st.markdown(
        """
        | Tên | Mô tả | Phạm vi |
        |-----|-------|--------|
        | **Wins** | Số chiến thắng trong mùa giải | 0-24 |
        | **Podiums** | Số lần cán đích trong top 3 | 0-24 |
        | **Avg Grid** | Vị trí xuất phát trung bình | 1.0-20.0 |
        | **Age** | Độ tuổi của tay đua | 18-45 |
        | **Experience** | Số mùa giải đã tham gia | 0-20 |
        """
    )

    st.divider()

    st.subheader("Target Variable")
    st.markdown(
        """
        - **is_champion**: Nhị phân (0/1) - Tay đua có vô địch mùa giải hay không
        """
    )

    st.divider()

    st.subheader("Hiệu suất Mô hình")
    st.markdown(
        """
        - **Dữ liệu Huấn luyện**: 1990 - 2022 (885 mẫu)
        - **Dữ liệu Kiểm thử**: 2023 (22 mẫu)
        - **Độ cân bằng Lớp**: Negative=852, Positive=33
        - **Metric Đánh giá**: ROC-AUC (Random Forest best = 0.9948)
        """
    )
