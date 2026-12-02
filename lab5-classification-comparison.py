from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
import streamlit as st

# ---------------------------------------------------------
# 1. ตั้งค่าหน้า Streamlit
# ---------------------------------------------------------
st.set_page_config(page_title="Classification Model Comparison", layout="wide")

st.title("Lab5: เปรียบเทียบอัลกอริทึมการจำแนกข้อมูล")
st.write(
    "โปรแกรมจำแนกข้อมูลด้วย **Naive Bayes, Decision Tree และ K-NN** "
    "ใช้อัตราส่วน **Train 70% / Test 30%**"
)

# ---------------------------------------------------------
# 2. การโหลดข้อมูลและเตรียมข้อมูล (Data Ingestion & Preprocessing)
# ---------------------------------------------------------
sample_data_path = (
    Path(__file__).resolve().parent / "World Population Growth.csv"
)

df = None
if sample_data_path.exists():
    df = pd.read_csv(sample_data_path)

if df is not None:
    st.subheader("📋 ตัวอย่างข้อมูล (Dataset Preview)")
    st.dataframe(df.head(), use_container_width=True)

    # ทำความสะอาดข้อมูลเบื้องต้น (เช่น ตัวเลขที่มีเครื่องหมาย , หรือ %)
    df_clean = df.copy()
    for col in df_clean.columns:
        if pd.api.types.is_string_dtype(df_clean[col]):
            try:
                cleaned = (
                    df_clean[col]
                    .astype(str)
                    .str.replace("%", "", regex=False)
                    .str.replace(",", "", regex=False)
                    .str.strip()
                )
                df_clean[col] = pd.to_numeric(cleaned)
            except Exception:
                pass

    st.sidebar.header("⚙️ ตั้งค่า Model & Target")
    all_columns = df_clean.columns.tolist()

    # เลือก Target Column (คอลัมน์ผลลัพธ์)
    target_col = st.sidebar.selectbox("เลือก Target (คอลัมน์เป้าหมาย):", all_columns, index=len(all_columns)-1)

    # หาก Target เป็นตัวเลขต่อเนื่อง (Continuous) แปลงให้เป็นหมวดหมู่ (Binary/Categorical) สำหรับการทำ Classification
    y_raw = df_clean[target_col]
    if y_raw.dtype in [np.float64, np.int64] and y_raw.nunique() > 10:
        median_val = y_raw.median()
        y = (y_raw > median_val).astype(int)
        st.sidebar.warning(f"Target เป็นค่าต่อเนื่อง -> แปลงเป็น Binary Class (0/1) โดยใช้ค่า Median ({median_val})")
    else:
        le = LabelEncoder()
        y = le.fit_transform(y_raw.astype(str))

    # เลือก Features (ตัวแปรต้น)
    feature_cols = [c for c in all_columns if c != target_col]
    selected_features = st.sidebar.multiselect(
        "เลือก Features สำหรับเทรน:", feature_cols, default=feature_cols
    )

    if len(selected_features) == 0:
        st.error("กรุณาเลือก Feature อย่างน้อย 1 คอลัมน์")
    else:
        X = df_clean[selected_features]

        # ---------------------------------------------------------
        # 3. การแบ่งข้อมูล Train 70% / Test 30% และ Scale ข้อมูล
        # ---------------------------------------------------------
        # ตามโจทย์กำหนด: Train 70%, Test 30% (test_size = 0.30)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.30, random_state=42, stratify=y if len(np.unique(y)) > 1 else None
        )

        # Standard Scaling สำหรับ K-NN
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # ---------------------------------------------------------
        # 4. กำหนดแบบจำลอง (Models)
        # ---------------------------------------------------------
        models = {
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Naive Bayes": GaussianNB(),
            "K-Nearest Neighbors (KNN)": KNeighborsClassifier(n_neighbors=5),
        }

        # ---------------------------------------------------------
        # 5. เทรนและประเมินผลลัพธ์ (Evaluation)
        # ---------------------------------------------------------
        results = []
        predictions = {}

        for name, model in models.items():
            if name == "K-Nearest Neighbors (KNN)":
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
            predictions[name] = y_pred

            # คำนวณ Metrics ตามโจทย์
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

            results.append({
                "Algorithm": name,
                "Accuracy": acc,
                "Precision": prec,
                "Recall": rec,
                "F-measure (F1)": f1
            })

        results_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False).reset_index(drop=True)

        # ---------------------------------------------------------
        # 6. แสดงผลลัพธ์และการเปรียบเทียบ
        # ---------------------------------------------------------
        st.divider()
        st.subheader("📊 ตารางเปรียบเทียบประสิทธิภาพของแต่ละวิธี (Train 70% / Test 30%)")
        
        # จัดรูปแบบตัวเลขทศนิยม 4 ตำแหน่ง
        formatted_df = results_df.copy()
        for col in ["Accuracy", "Precision", "Recall", "F-measure (F1)"]:
            formatted_df[col] = formatted_df[col].apply(lambda x: f"{x:.4f}")

        st.dataframe(formatted_df, use_container_width=True)

        # แสดงอัลกอริทึมที่มีค่า Accuracy สูงสุด ถ้ามีหลายอัลกอริทึมให้แสดงชื่อครบ
        best_accuracy = results_df["Accuracy"].max()
        best_models = results_df[results_df["Accuracy"] == best_accuracy]
        best_model_names = ", ".join(best_models["Algorithm"])
        best_model_details = ", ".join(
            f"{row['Algorithm']} (Accuracy = {row['Accuracy']:.4f}, F-measure = {row['F-measure (F1)']:.4f})"
            for _, row in best_models.iterrows()
        )
        st.success(f"🏆 **อัลกอริทึมที่ให้ค่า Accuracy สูงที่สุด:** {best_model_names}\n{best_model_details}")

        # กราฟสรุป Accuracy ของแต่ละอัลกอริทึม
        st.subheader("📉 กราฟสรุปอัลกอริทึมที่ดีที่สุด")
        summary_fig, summary_ax = plt.subplots(figsize=(10, 4))
        summary_ax.bar(
            results_df["Algorithm"],
            results_df["Accuracy"],
            color=[
                "#2ecc71" if algorithm in best_models["Algorithm"].values else "#b3cde0"
                for algorithm in results_df["Algorithm"]
            ],
        )
        summary_ax.set_title("The accuracy of each algorithm", fontsize=14)
        summary_ax.set_xlabel("Algorithm")
        summary_ax.set_ylabel("Accuracy")
        summary_ax.set_ylim(0, 1.1)
        summary_ax.tick_params(axis="x", rotation=15)

        for x, value in zip(summary_ax.patches, results_df["Accuracy"]):
            summary_ax.text(x.get_x() + x.get_width() / 2, value + 0.02, f"{value:.4f}", ha="center")

        st.pyplot(summary_fig)

        # Confusion Matrix: แถวเป็นค่าที่ทำนาย คอลัมน์เป็นค่าจริง
        st.subheader("📈 Confusion Matrix ของแต่ละอัลกอริทึม")
        class_labels = np.unique(np.concatenate((y_test, *predictions.values())))
        is_binary = len(class_labels) == 2
        if is_binary:
            class_labels = np.array([1, 0])
            display_labels = ["Positive", "Negative"]
        elif "le" in locals():
            display_labels = le.inverse_transform(class_labels.astype(int))
        else:
            display_labels = class_labels.astype(str)

        fig, axes = plt.subplots(1, len(models), figsize=(12, 4))
        for ax, (name, y_pred) in zip(axes, predictions.items()):
            matrix = confusion_matrix(y_pred, y_test, labels=class_labels)
            if is_binary:
                annotations = np.array([
                    [f"TP\n{matrix[0, 0]}", f"FP\n{matrix[0, 1]}"],
                    [f"FN\n{matrix[1, 0]}", f"TN\n{matrix[1, 1]}"],
                ])
            else:
                annotations = True
            sns.heatmap(
                matrix,
                annot=annotations,
                fmt="" if is_binary else "d",
                cmap="Reds",
                cbar=False,
                square=True,
                xticklabels=display_labels,
                yticklabels=display_labels,
                linewidths=1,
                linecolor="white",
                annot_kws={"size": 10},
                ax=ax,
            )
            ax.set_title(name, fontsize=12)
            ax.set_xlabel("Actual Value", fontsize=10)
            ax.set_ylabel("Predicted Value", fontsize=10)
            ax.tick_params(labelsize=9)
        fig.tight_layout()
        st.pyplot(fig)

else:
    st.warning("ไม่พบไฟล์ตัวอย่าง 'World Population Growth.csv'")