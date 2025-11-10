import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import math
import shap
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import xgboost as xgb
import lightgbm as lgb

st.set_page_config(page_title="Marriage Trends ML Suite", layout="wide")
st.title("💍 Marriage Trends in India - ML Dashboard Pro")

uploaded_file = st.sidebar.file_uploader("📂 Upload your marriage_data_india.csv file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success("✅ File uploaded successfully!")

    if 'Years_Since_Marriage' not in df.columns:
        st.error("❌ The uploaded file must contain a 'Years_Since_Marriage' column.")
        st.stop()

    df = df.drop(columns=['ID'], errors='ignore')
    df = df.dropna()

    y = df['Years_Since_Marriage']
    X = df.drop(columns=['Years_Since_Marriage'])
    X_encoded = pd.get_dummies(X)
    X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_encoded)

    # Sidebar sliders (after X_encoded is defined)
    st.sidebar.markdown("🎛️ **Tuning Options**")
    k_value = st.sidebar.slider("Number of Clusters (K)", 2, 10, 3)
    pca_components = st.sidebar.slider("PCA Components", 2, min(10, X_encoded.shape[1]), 2)

    st.sidebar.subheader("🧠 Select Models to Train")
    models_to_run = st.sidebar.multiselect(
        "Choose models",
        ["Linear Regression", "Ridge", "Lasso", "ElasticNet", "Random Forest", "Decision Tree", "SVR",
         "KNN", "Gradient Boosting", "XGBoost", "LightGBM", "Voting Regressor"],
        default=["Linear Regression", "Random Forest"]
    )

    trained_models = {}
    results = []

    for model_name in models_to_run:
        if model_name == "Linear Regression":
            model = LinearRegression()
        elif model_name == "Ridge":
            model = Ridge()
        elif model_name == "Lasso":
            model = Lasso()
        elif model_name == "ElasticNet":
            model = ElasticNet()
        elif model_name == "Random Forest":
            model = RandomForestRegressor(n_estimators=100, random_state=42)
        elif model_name == "Decision Tree":
            model = DecisionTreeRegressor(random_state=42)
        elif model_name == "SVR":
            model = SVR()
        elif model_name == "KNN":
            model = KNeighborsRegressor()
        elif model_name == "Gradient Boosting":
            model = GradientBoostingRegressor()
        elif model_name == "XGBoost":
            model = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)
        elif model_name == "LightGBM":
            model = lgb.LGBMRegressor()
        elif model_name == "Voting Regressor":
            model = VotingRegressor(estimators=[
                ('lr', LinearRegression()), 
                ('rf', RandomForestRegressor(n_estimators=50, random_state=42))
            ])
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = math.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        trained_models[model_name] = model
        results.append({"Model": model_name, "R2": r2, "RMSE": rmse, "MAE": mae, "MSE": mse})

    result_df = pd.DataFrame(results).sort_values(by="R2", ascending=False)
    st.subheader("📊 Model Comparison")
    st.dataframe(result_df)
    st.bar_chart(result_df.set_index("Model")[["R2", "RMSE", "MAE"]])

    # Cross-validation
    if st.checkbox("🧪 Run Cross-Validation"):
        cv_scores = []
        for name, model in trained_models.items():
            try:
                scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
                cv_scores.append({"Model": name, "CV R² Mean": np.mean(scores), "CV R² Std": np.std(scores)})
            except Exception as e:
                st.warning(f"CV failed for {name}: {e}")
        st.subheader("✅ Cross-Validation Results")
        st.dataframe(pd.DataFrame(cv_scores))

    # SHAP Explainability
    if st.checkbox("🧠 Show SHAP Explainability (Tree models only)"):
        for name, model in trained_models.items():
            if hasattr(model, "feature_importances_"):
                explainer = shap.Explainer(model, X_test)
                shap_values = explainer(X_test)
                st.write(f"#### SHAP Summary for {name}")
                shap.plots.beeswarm(shap_values, max_display=10, show=False)
                st.pyplot(bbox_inches='tight', dpi=300)

    # Save models
    if st.checkbox("💾 Save Trained Models"):
        os.makedirs("saved_models", exist_ok=True)
        for name, model in trained_models.items():
            joblib.dump(model, f"saved_models/{name.replace(' ', '_')}.pkl")
        st.success("✅ Models saved to 'saved_models/'")

    # Load model & predict
    st.sidebar.markdown("📂 Load Saved Model")
    loaded_model_file = st.sidebar.file_uploader("Upload .pkl model", type=["pkl"])
    if loaded_model_file is not None:
        try:
            loaded_model = joblib.load(loaded_model_file)
            st.sidebar.success("✅ Model loaded!")
            user_input = st.sidebar.text_input("Enter features (comma-separated):")
            if user_input:
                user_data = np.array([float(x) for x in user_input.split(",")]).reshape(1, -1)
                pred = loaded_model.predict(user_data)
                st.sidebar.write(f"📈 Prediction: `{pred[0]:.2f}`")
        except Exception as e:
            st.sidebar.error(f"Loading failed: {e}")

    # PCA + Clustering
    st.subheader("🌀 PCA + K-Means Clustering")
    pca = PCA(n_components=pca_components)
    X_pca = pca.fit_transform(X_scaled)
    kmeans = KMeans(n_clusters=k_value, random_state=42)
    clusters = kmeans.fit_predict(X_scaled)
    df['Cluster'] = clusters
    fig, ax = plt.subplots()
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=clusters, palette='Set2', ax=ax)
    ax.set_title(f"PCA ({pca_components}D) - KMeans (K={k_value})")
    st.pyplot(fig)
    st.write("Explained Variance:", pca.explained_variance_ratio_)

    with st.expander("📝 Documentation"):
        st.markdown("""
        ### 📚 Dataset Description
        This dataset contains information about marriage trends in India.

        ### 🧠 Model Types
        - Linear models: LR, Ridge, Lasso, ElasticNet
        - Tree-based: RF, DT, GB, XGBoost, LightGBM
        - Others: SVR, KNN, Voting

        ### 📏 Metrics
        - R², RMSE, MAE, MSE

        ### 💡 Tips
        - Use sidebar sliders and controls to experiment.
        - SHAP plots show which features matter most.
        - Save and reuse trained models with .pkl files.
        """)
