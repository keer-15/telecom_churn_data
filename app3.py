import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from imblearn.over_sampling import SMOTE

st.set_page_config(page_title="Telecom Churn Predictor", page_icon="📱", layout="centered")

st.title("📱 Telecom Customer Churn Predictor")
st.markdown("Predict whether a customer will **Leave** or **Stay** with the telecom company!")
st.markdown("---")

@st.cache_resource
def load_and_train():
    df = pd.read_csv("telecom_churn_data.csv")
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.dropna()
    df = df.drop_duplicates()
    df.drop('customerID', axis=1, inplace=True)

    le = LabelEncoder()
    for col in df.select_dtypes(include='object').columns:
        df[col] = le.fit_transform(df[col])

    X = df.drop('Churn', axis=1)
    y = df['Churn']
    feature_names = X.columns.tolist()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    smote = SMOTE(random_state=42)
    X_train, y_train = smote.fit_resample(X_train, y_train)

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "Logistic Regression": LogisticRegression(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "KNN": KNeighborsClassifier()
    }

    trained = {}
    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        trained[name] = model
        results.append([
            name,
            round(accuracy_score(y_test, y_pred) * 100, 2),
            round(precision_score(y_test, y_pred) * 100, 2),
            round(recall_score(y_test, y_pred) * 100, 2),
            round(f1_score(y_test, y_pred) * 100, 2),
            round(roc_auc_score(y_test, y_prob) * 100, 2)
        ])

    results_df = pd.DataFrame(results, columns=['Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC'])
    return trained, results_df, scaler, feature_names

trained, results_df, scaler, feature_names = load_and_train()

# Sidebar
st.sidebar.header("📋 Enter Customer Details")

gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
senior_citizen = st.sidebar.selectbox("Senior Citizen", ["No", "Yes"])
partner = st.sidebar.selectbox("Partner", ["No", "Yes"])
dependents = st.sidebar.selectbox("Dependents", ["No", "Yes"])
tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
phone_service = st.sidebar.selectbox("Phone Service", ["No", "Yes"])
multiple_lines = st.sidebar.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
internet_service = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
online_security = st.sidebar.selectbox("Online Security", ["No", "Yes", "No internet service"])
online_backup = st.sidebar.selectbox("Online Backup", ["No", "Yes", "No internet service"])
device_protection = st.sidebar.selectbox("Device Protection", ["No", "Yes", "No internet service"])
tech_support = st.sidebar.selectbox("Tech Support", ["No", "Yes", "No internet service"])
streaming_tv = st.sidebar.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
streaming_movies = st.sidebar.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
contract = st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless_billing = st.sidebar.selectbox("Paperless Billing", ["No", "Yes"])
payment_method = st.sidebar.selectbox("Payment Method", ["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"])
monthly_charges = st.sidebar.slider("Monthly Charges ($)", 18, 120, 65)
total_charges = st.sidebar.slider("Total Charges ($)", 18, 8700, 1500)
model_choice = st.sidebar.radio("Choose Model", list(trained.keys()))

# Encoding maps
encode = {
    "Female": 0, "Male": 1,
    "No": 0, "Yes": 1,
    "No phone service": 2,
    "No internet service": 2,
    "DSL": 0, "Fiber optic": 1,
    "Month-to-month": 0, "One year": 1, "Two year": 2,
    "Bank transfer (automatic)": 0, "Credit card (automatic)": 1,
    "Electronic check": 2, "Mailed check": 3
}

if st.sidebar.button("🔮 Predict Churn"):
    input_data = np.array([[
        encode[gender], 1 if senior_citizen == "Yes" else 0,
        encode[partner], encode[dependents], tenure,
        encode[phone_service], encode[multiple_lines],
        encode[internet_service], encode[online_security],
        encode[online_backup], encode[device_protection],
        encode[tech_support], encode[streaming_tv],
        encode[streaming_movies], encode[contract],
        encode[paperless_billing], encode[payment_method],
        monthly_charges, total_charges
    ]])

    input_scaled = scaler.transform(input_data)
    prediction = trained[model_choice].predict(input_scaled)[0]
    probability = trained[model_choice].predict_proba(input_scaled)[0]

    if prediction == 1:
        st.error(f"### ⚠️ Customer is likely to CHURN!")
        st.error(f"Probability of Churning: **{probability[1]*100:.1f}%**")
        st.warning("💡 Consider offering a retention deal or long-term contract!")
    else:
        st.success(f"### ✅ Customer is likely to STAY!")
        st.success(f"Probability of Staying: **{probability[0]*100:.1f}%**")

# Model Performance
st.markdown("## 📊 Model Performance Comparison")
st.dataframe(results_df.sort_values(by='F1', ascending=False).style.highlight_max(axis=0, color='lightgreen'))

st.markdown("---")
st.markdown("### 💡 Key Insights")
st.markdown("""
- 📈 **High monthly charges** → higher churn risk
- 📅 **Month-to-month contracts** → higher churn risk
- 🛠️ **No tech support** → higher churn risk
- ⏱️ **Short tenure** → higher churn risk
""")
st.markdown("---")
st.markdown("Made with ❤️ using Streamlit")
