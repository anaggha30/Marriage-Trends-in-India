
# Add-on: SHAP, Model Saving/Loading, Sliders, CV, and Docs

# --- Sidebar controls ---
import streamlit as st

st.sidebar.markdown("🎛️ **Tuning Options**")
k_value = st.sidebar.slider("Number of Clusters (K)", 2, 10, 3)
pca_components = st.sidebar.slider("PCA Components", 2, min(10, X_encoded.shape[1]), 2)

# --- Cross-validation ---
if st.checkbox("🧪 Run Cross-Validation (on selected models)"):
    cv_scores = []
    for model_name, model in trained_models.items():
        try:
            scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
            cv_scores.append({"Model": model_name, "CV R² Mean": np.mean(scores), "CV R² Std": np.std(scores)})
        except Exception as e:
            st.warning(f"CV failed for {model_name}: {e}")
    if cv_scores:
        st.subheader("✅ Cross-Validation Scores")
        st.dataframe(pd.DataFrame(cv_scores).sort_values(by="CV R² Mean", ascending=False))

# --- SHAP Explainability ---
if st.checkbox("🧠 Show SHAP Explainability (Tree models only)"):
    for name, model in trained_models.items():
        if hasattr(model, "feature_importances_"):
            explainer = shap.Explainer(model, X_test)
            shap_values = explainer(X_test)
            st.write(f"#### SHAP Summary for {name}")
            fig_shap = shap.plots.beeswarm(shap_values, max_display=10, show=False)
            st.pyplot(bbox_inches='tight', dpi=300)

# --- Save Models ---
if st.checkbox("💾 Save Trained Models"):
    save_dir = "saved_models"
    os.makedirs(save_dir, exist_ok=True)
    for name, model in trained_models.items():
        joblib.dump(model, os.path.join(save_dir, f"{name.replace(' ', '_')}.pkl"))
    st.success("✅ Models saved to 'saved_models' directory")

# --- Load Model for Prediction ---
st.sidebar.markdown("📂 Load Saved Model")
loaded_model_file = st.sidebar.file_uploader("Upload a saved .pkl model", type=["pkl"])
if loaded_model_file is not None:
    try:
        loaded_model = joblib.load(loaded_model_file)
        st.sidebar.success("✅ Model loaded successfully!")
        user_input = st.sidebar.text_input("Enter values as comma-separated features (same order as training):")
        if user_input:
            try:
                user_data = np.array([float(x) for x in user_input.split(",")]).reshape(1, -1)
                prediction = loaded_model.predict(user_data)
                st.sidebar.write(f"📈 Prediction: `{prediction[0]:.2f}`")
            except Exception as e:
                st.sidebar.error(f"Prediction failed: {e}")
    except Exception as e:
        st.sidebar.error(f"Model loading failed: {e}")

# --- PCA and K-Means Visualization ---
st.subheader("🌀 Updated PCA & Clustering with Controls")
pca = PCA(n_components=pca_components)
X_pca = pca.fit_transform(X_scaled)
kmeans = KMeans(n_clusters=k_value, random_state=42)
clusters = kmeans.fit_predict(X_scaled)
df['Cluster'] = clusters
fig4, ax4 = plt.subplots()
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=clusters, palette='Set2', ax=ax4)
ax4.set_title(f"K-Means Clusters (K={k_value}) on PCA ({pca_components}D)")
st.pyplot(fig4)

# --- Documentation Tabs ---
with st.expander("📝 Documentation"):
    st.markdown("""
    ### 📚 Dataset Description
    This dataset contains information on marriage trends across India with features like:
    - Age at Marriage
    - Type of Marriage
    - Duration Since Marriage
    - Other socio-demographic attributes

    ### 🧠 Model Descriptions
    - **Linear Regression**: Simple linear model
    - **Random Forest**: Ensemble of decision trees
    - **XGBoost/LightGBM**: Gradient boosting models
    - **SVR/KNN**: Distance-based models

    ### 📏 Metrics Explained
    - **R² Score**: Proportion of variance explained
    - **RMSE**: Root Mean Squared Error
    - **MAE**: Mean Absolute Error
    - **MSE**: Mean Squared Error

    ### 💡 Usage Tips
    - Use sidebar to select/tune models
    - Use SHAP to explain predictions
    - Save and load models from the sidebar
    """)
