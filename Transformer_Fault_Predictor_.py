import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

# Load trained models
rf_model = joblib.load("random_forest_model.pkl")
dt_model = joblib.load("decision_tree_model.pkl")
xgb_model = joblib.load("xgboost_model.pkl")

# Define feature columns
gas_features = ['H2', 'Ch4', 'C2h6', 'C2h4', 'C2h2']

# Label mapping for interpretation
label_map = {
    0: 'High energy discharge',
    1: 'High temperature overheating',
    2: 'Low energy discharge',
    3: 'Medium and low temperature overheating',
    4: 'Partial discharge',
    5: 'normal'
}

# Reverse mapping
inv_label_map = {v: k for k, v in label_map.items()}

# Define model dictionary
models = {
    "Random Forest": rf_model,
    "Decision Tree": dt_model,
    "XGBoost": xgb_model
}

st.set_page_config(page_title="Transformer Fault Predictor", layout="wide")
st.title("TRANSFORMER FAULT CLASSIFIER")

# Tabs
intro_tab, predict_tab, insights_tab, about_tab = st.tabs(["HOME", "PREDICTION", "MODEL INSIGHTS", "ABOUT MODELS"])

# --- HOME TAB ---
with intro_tab:
    st.markdown("""
        ## Welcome to the Transformer Fault Classifier App!
        This app uses AI/ML to predict **transformer fault types** using results gotten from **Dissolved Gas Analysis (DGA)** data.

        **Key Features:**
        - Upload CSV or enter values manually
        - Choose between 3 models: Random Forest, Decision Tree, XGBoost
        - See results and model insights visually
        - Understand model performance

        You can now try it out by switching to the **Prediction** tab!
    """)

# --- PREDICTION TAB ---
with predict_tab:
    st.subheader("Make a Prediction by uploading a csv file or by inputting the corresponding values of the gases")
    model_choice = st.selectbox("Choose a model", list(models.keys()))
    input_mode = st.radio("Input method", ["Manual Entry", "Upload CSV"])

    if input_mode == "Manual Entry":
        values = {}
        col1, col2, col3 = st.columns(3)
        with col1:
            values['H2'] = st.number_input("H2", min_value=0.0, value=100.0)
            values['Ch4'] = st.number_input("Ch4", min_value=0.0, value=100.0)
        with col2:
            values['C2h6'] = st.number_input("C2h6", min_value=0.0, value=100.0)
            values['C2h4'] = st.number_input("C2h4", min_value=0.0, value=0.0)
        with col3:
            values['C2h2'] = st.number_input("C2h2", min_value=0.0, value=50.0)

        if st.button("Predict"):
            input_df = pd.DataFrame([values])
            prediction = models[model_choice].predict(input_df)[0]
            st.success(f"Predicted Fault Type: **{label_map[prediction]}**")

    else:
        uploaded_file = st.file_uploader("Upload a CSV file with the required gas columns", type=["csv"])
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            if all(col in df.columns for col in gas_features):
                preds = models[model_choice].predict(df[gas_features])
                df['Predicted Fault'] = [label_map[p] for p in preds]
                st.write(df)
                st.download_button("Download Predictions", df.to_csv(index=False), file_name="predictions.csv")
            else:
                st.error(f"CSV must contain the following columns: {gas_features}")

# --- MODEL INSIGHTS TAB ---
with insights_tab:
    st.subheader("Model Performance and Insights")

    # Load the test set and predictions (you can adjust paths or use stored predictions)
    test_data = pd.read_csv("final_cleaned_transformer_faults.csv")
    X = test_data[gas_features]
    y = test_data['Type']

    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    pred_results = {
        'Decision Tree': dt_model.predict(X_test),
        'Random Forest': rf_model.predict(X_test),
        'XGBoost': xgb_model.predict(X_test)
    }

    # Accuracy bar chart
    st.markdown("### Accuracy Comparison")
    accs = {name: accuracy_score(y_test, pred) for name, pred in pred_results.items()}
    acc_df = pd.DataFrame.from_dict(accs, orient='index', columns=['Accuracy'])
    st.bar_chart(acc_df)

    # Feature importance
    st.markdown("### Feature Importances")
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(x=rf_model.feature_importances_, y=gas_features, ax=axs[0], palette="viridis")
    axs[0].set_title("Random Forest")
    sns.barplot(x=xgb_model.feature_importances_, y=gas_features, ax=axs[1], palette="magma")
    axs[1].set_title("XGBoost")
    st.pyplot(fig)

    # Classification metrics chart
    st.markdown("### Precision, Recall, F1-Score")
    from sklearn.metrics import classification_report
    metrics_df = pd.DataFrame()
    for name, pred in pred_results.items():
        report = classification_report(y_test, pred, output_dict=True)
        temp = pd.DataFrame(report['weighted avg'], index=[name])
        metrics_df = pd.concat([metrics_df, temp])
    st.bar_chart(metrics_df[['precision', 'recall', 'f1-score']])

# --- ABOUT TAB ---
with about_tab:
    st.subheader("About the Models")
    st.markdown("""
    **1. Decision Tree:**
    - A straightforward model that makes decisions by asking a series of “yes” or “no” questions based on the input values. It's easy to understand and visualize how it arrives at predictions.

    **2. Random Forest:**
    - This is like having a team of decision trees work together. Each tree gives its opinion, and the forest combines them for a more reliable and accurate prediction.

    **3. XGBoost:**
    - A high-performance model that builds trees one after the other, each learning from the previous one mistakes. It is especially effective for structured datasets like the one we're using.

    **What We are Feeding Into the Model:**
    **Input Gases:**
    Hydrogen (H₂), Methane (CH₄), Ethane (C₂H₆), Ethylene (C₂H₄), and Acetylene (C₂H₂)

    **Output Prediction:**
    The model predicts the type of transformer fault, such as High Energy Discharge, Overheating, Partial Discharge, and others based on the gas concentrations.
    
    Built by **AJETUNMOBI Victor J.** for DSA INCUBATOR AI/ML Capstone Final Project
    """)
