# 💰 EMIPredict AI - Intelligent Financial Risk Assessment Platform

### 🚀 Predict EMI Eligibility & Maximum EMI Amount Using Machine Learning

---

## 🪙 **Overview**

**EMIPredict AI** is an intelligent financial risk assessment platform that leverages **machine learning** to evaluate a customer’s EMI eligibility and predict the maximum safe EMI amount.  
This project automates loan decision-making for **banks, NBFCs, and FinTech companies**, reducing manual underwriting time and improving accuracy through data-driven insights.

Built with **Python, XGBoost, Streamlit, and MLflow**, this platform combines robust model performance with real-time usability and explainability.

---

## 🧩 **Problem Statement**

Traditional EMI approval systems rely heavily on manual evaluations, often leading to slow, inconsistent, and error-prone decisions.  
**EMIPredict AI** solves this by using predictive analytics to:
- Assess **EMI eligibility** (Eligible / High_Risk / Not_Eligible)
- Estimate **maximum monthly EMI** affordable for each customer
- Provide instant, transparent results through a Streamlit web interface

---

## 📊 **Dataset Overview**

- **Records:** 400,000 financial profiles  
- **Features:** 22 input variables + engineered ratios  
- **Targets:**  
  - *Classification:* EMI Eligibility (3 classes)  
  - *Regression:* Max Monthly EMI (continuous)  
- **Scenarios:** E-commerce, Home Appliances, Vehicle, Personal Loan, Education

## 📂 Dataset Access

Due to dataset size constraints, the complete 400,000-record dataset is hosted externally.  
You can download it using the link below:

👉 [Download EMI Dataset (Google Drive)](https://drive.google.com/file/d/1WaZp7YJK2lan5MTdKlvuPfzOpSV8_u2r/view?usp=sharing)
---

## ⚙️ **Tech Stack**

| Layer | Tools & Technologies |
|--------|----------------------|
| **Language** | Python 3.x |
| **Data Analysis** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Machine Learning** | Scikit-learn, XGBoost |
| **Experiment Tracking** | MLflow |
| **Web App** | Streamlit |
| **Model Serialization** | Joblib |
| **Deployment** | Streamlit Cloud |

---

## 🧠 **Approach**

1️⃣ **Data Preparation & Cleaning** – Missing value handling, dtype correction, duplicate removal  
2️⃣ **Exploratory Data Analysis (EDA)** – Distribution, correlations, outlier patterns  
3️⃣ **Feature Engineering** –  
   - Debt-to-Income Ratio  
   - Expense-to-Income Ratio  
   - Affordability Ratio  
   - Savings Potential  
   - Loan–Tenure & Credit–Income Interactions  
4️⃣ **Model Development** –  
   - *Classification:* Logistic Regression, Random Forest, XGBoost  
   - *Regression:* Linear Regression, Random Forest, XGBoost  
5️⃣ **Model Tracking (MLflow)** – Logged metrics, parameters, and artifacts  
6️⃣ **Streamlit App** – Real-time user predictions, visualization, MLflow integration  
7️⃣ **Cloud Deployment** – Streamlit Cloud + GitHub CI/CD pipeline

---

## 🏆 **Model Performance**

| Task | Best Model | Accuracy / R² | Key Metric |
|------|-------------|---------------|-------------|
| **Classification (Eligibility)** | XGBoost Classifier | 96.48% Accuracy | ROC-AUC = 0.9913 |
| **Regression (Max EMI)** | XGBoost Regressor | R² = 0.9619 | RMSE ≈ 1472 INR |

---

## 🌐 **Application Features**

- Real-time EMI eligibility & EMI amount prediction  
- Interactive data visualization dashboard  
- MLflow-backed model tracking and version control  
- Secure and responsive Streamlit UI  
- Data explorer for uploaded CSVs  
- Color-coded result interpretation (✅ Eligible, ⚠️ High Risk, ❌ Not Eligible)

---

## 🧾 **Installation & Usage**

### 🔧 **1. Clone Repository**
```bash
git clone https://github.com/<your-username>/EMIPredict-AI-Financial-Risk-Assessment.git
cd EMIPredict-AI-Financial-Risk-Assessment
````

### 🧱 **2. Create Virtual Environment**

```bash
python -m venv venv
venv\Scripts\activate   # (Windows)
source venv/bin/activate   # (Mac/Linux)
```

### 📦 **3. Install Dependencies**

```bash
pip install -r requirements.txt
```

### ⚙️ **4. Run Streamlit App**

```bash
streamlit run app.py
```

### 🔍 **5. (Optional) Launch MLflow UI**

```bash
mlflow ui --port 5000
```

Then open [http://localhost:5000](http://localhost:5000) in your browser.

---

## 🧰 **Project Structure**

```
📦 EMIPredict-AI-Financial-Risk-Assessment
├── app.py                         # Streamlit app
├── feature_columns.pkl             # Saved training feature schema
├── requirements.txt
├── EMI-PredictAI.ipynb
└── README.md
```

---

## 🏁 **Results & Insights**

* EMI eligibility can be predicted with **>96% accuracy**
* Model explains **key risk drivers** (income, debt ratio, credit score)
* Automated platform reduces decision time by **~80%**
* Deployable web app ensures real-time accessibility for lenders

---

## 🔮 **Future Enhancements**

* Integration with **real-time credit bureau APIs**
* Automated model retraining pipeline
* Advanced **behavioral scoring** using deep learning
* Multi-language user interface for financial advisors

---

## 👨‍💻 **Developed By**

**VIGNESHA S**
*Machine Learning & Data Science Project — Labmentix Project 11*


🔗 LinkedIn: [linkedin.com/in/vignesha-s](https://linkedin.com/in/vignesha-s)

```
