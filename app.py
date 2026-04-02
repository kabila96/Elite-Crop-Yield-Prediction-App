import io
import base64
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor

# ---------------------------
# PAGE CONFIG
# ---------------------------
st.set_page_config(
    page_title="Elite Crop Yield Prediction App",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------
# STYLING
# ---------------------------
st.markdown(
    """
    <style>
    .main {
        background: linear-gradient(180deg, #07111a 0%, #0b1722 100%);
    }
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }
    .hero {
        padding: 1.4rem 1.6rem;
        border-radius: 24px;
        background: linear-gradient(135deg, rgba(26,111,74,0.92), rgba(11,35,58,0.95));
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: 0 10px 30px rgba(0,0,0,0.25);
        margin-bottom: 1rem;
    }
    .hero h1 {
        color: #f7fbf8;
        font-size: 2.3rem;
        margin-bottom: 0.25rem;
    }
    .hero p {
        color: #d6e8dc;
        font-size: 1rem;
        margin-bottom: 0;
    }
    .brand-badge {
        display: inline-block;
        margin-top: 0.8rem;
        padding: 0.35rem 0.7rem;
        border-radius: 999px;
        background: rgba(255,255,255,0.12);
        color: #f2f6f3;
        font-size: 0.9rem;
        font-weight: 600;
    }
    .metric-card {
        border-radius: 22px;
        padding: 1rem 1.1rem;
        background: linear-gradient(180deg, rgba(255,255,255,0.06), rgba(255,255,255,0.03));
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: 0 10px 25px rgba(0,0,0,0.18);
    }
    .metric-title {
        color: #a7bdc9;
        font-size: 0.9rem;
        margin-bottom: 0.2rem;
    }
    .metric-value {
        color: #f6fbff;
        font-size: 1.7rem;
        font-weight: 700;
    }
    .section-card {
        border-radius: 22px;
        padding: 1.1rem 1.2rem;
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.07);
        margin-bottom: 1rem;
    }
    .small-note {
        color: #b8c7d1;
        font-size: 0.92rem;
    }
    .stDownloadButton button, .stButton button {
        border-radius: 12px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

FEATURES = [
    "rainfall_mm",
    "soil_quality_index",
    "farm_size_hectares",
    "sunlight_hours",
    "fertilizer_kg",
]
TARGET = "crop_yield"
DATA_PATH = Path("crop_yield_data.csv")
MODEL_PATH = Path("elite_crop_yield_xgb.joblib")

# ---------------------------
# HELPERS
# ---------------------------
@st.cache_data
def load_data(path: str = str(DATA_PATH)) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

@st.cache_resource
def train_or_load_model(df: pd.DataFrame):
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42
    )
    X_valid, X_test, y_valid, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42
    )

    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)
    else:
        search = RandomizedSearchCV(
            estimator=XGBRegressor(
                objective="reg:squarederror",
                random_state=42,
                n_jobs=2,
            ),
            param_distributions={
                "n_estimators": [150, 250, 350, 450],
                "max_depth": [3, 4, 5, 6],
                "learning_rate": [0.03, 0.05, 0.08, 0.1],
                "subsample": [0.75, 0.85, 1.0],
                "colsample_bytree": [0.75, 0.85, 1.0],
                "reg_alpha": [0, 0.01, 0.1],
                "reg_lambda": [1, 1.5, 2],
            },
            n_iter=18,
            cv=4,
            scoring="r2",
            random_state=42,
            verbose=0,
            n_jobs=1,
        )
        search.fit(X_train, y_train)
        model = search.best_estimator_
        joblib.dump(model, MODEL_PATH)

    y_pred = model.predict(X_test)
    metrics = {
        "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "MAE": float(mean_absolute_error(y_test, y_pred)),
        "R2": float(r2_score(y_test, y_pred)),
        "Train Rows": int(len(X_train)),
        "Test Rows": int(len(X_test)),
    }

    perm = permutation_importance(
        model, X_test, y_test, n_repeats=12, random_state=42, n_jobs=1
    )
    perm_df = pd.DataFrame(
        {"Feature": FEATURES, "Importance": perm.importances_mean}
    ).sort_values("Importance", ascending=False)

    feature_importance_df = pd.DataFrame(
        {
            "Feature": FEATURES,
            "Importance": model.feature_importances_,
        }
    ).sort_values("Importance", ascending=False)

    test_results = X_test.copy()
    test_results["Actual"] = y_test.values
    test_results["Predicted"] = y_pred
    test_results["Residual"] = test_results["Actual"] - test_results["Predicted"]

    return model, metrics, feature_importance_df, perm_df, test_results, X_train, X_test, y_train, y_test


def metric_card(title: str, value: str):
    st.markdown(
        f"""
        <div class='metric-card'>
            <div class='metric-title'>{title}</div>
            <div class='metric-value'>{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def to_excel_bytes(df_dict: dict[str, pd.DataFrame]) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for sheet_name, data in df_dict.items():
            data.to_excel(writer, sheet_name=sheet_name[:31], index=False)
    output.seek(0)
    return output.getvalue()


def fig_to_png_bytes(fig) -> bytes:
    bio = io.BytesIO()
    fig.savefig(bio, format="png", bbox_inches="tight", dpi=200)
    bio.seek(0)
    return bio.getvalue()


def build_html_report(metrics, feature_imp, perm_imp, single_prediction=None):
    pred_section = ""
    if single_prediction is not None:
        pred_section = f"""
        <div class='card'>
            <h2>Prediction Snapshot</h2>
            <p><strong>Predicted Crop Yield:</strong> {single_prediction:.2f}</p>
        </div>
        """

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset='utf-8'>
        <title>Crop Yield Prediction Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; background: #f5f7fb; color: #16202a; padding: 30px; }}
            .hero {{ background: linear-gradient(135deg, #1b6b4e, #0b2340); color: white; padding: 24px; border-radius: 20px; }}
            .card {{ background: white; padding: 20px; border-radius: 16px; margin-top: 18px; box-shadow: 0 8px 24px rgba(0,0,0,0.08); }}
            table {{ width: 100%; border-collapse: collapse; margin-top: 12px; }}
            th, td {{ border-bottom: 1px solid #e6ebf2; text-align: left; padding: 10px; }}
            th {{ background: #f0f4f8; }}
            .muted {{ color: #586574; }}
        </style>
    </head>
    <body>
        <div class='hero'>
            <h1>Elite Crop Yield Prediction Report</h1>
            <p>Created by Powell Andile Ndlovu Data Analyst</p>
            <p class='muted'>Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>

        <div class='card'>
            <h2>Model Performance</h2>
            <table>
                <tr><th>Metric</th><th>Value</th></tr>
                <tr><td>RMSE</td><td>{metrics['RMSE']:.4f}</td></tr>
                <tr><td>MAE</td><td>{metrics['MAE']:.4f}</td></tr>
                <tr><td>R²</td><td>{metrics['R2']:.4f}</td></tr>
                <tr><td>Training Rows</td><td>{metrics['Train Rows']}</td></tr>
                <tr><td>Testing Rows</td><td>{metrics['Test Rows']}</td></tr>
            </table>
        </div>

        {pred_section}

        <div class='card'>
            <h2>XGBoost Feature Importance</h2>
            {feature_imp.to_html(index=False)}
        </div>

        <div class='card'>
            <h2>Permutation Importance</h2>
            {perm_imp.to_html(index=False)}
        </div>

        <div class='card'>
            <h2>Interpretation Note</h2>
            <p>This dataset appears synthetic and formula-driven. Strong model performance shows pattern recovery within the simulated data space, not automatic real-world agronomic validity.</p>
        </div>
    </body>
    </html>
    """
    return html.encode("utf-8")


def plot_actual_vs_pred(test_results: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(test_results["Actual"], test_results["Predicted"], alpha=0.65)
    min_val = min(test_results["Actual"].min(), test_results["Predicted"].min())
    max_val = max(test_results["Actual"].max(), test_results["Predicted"].max())
    ax.plot([min_val, max_val], [min_val, max_val], linestyle="--")
    ax.set_title("Actual vs Predicted Crop Yield")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    return fig


def plot_residuals(test_results: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(test_results["Predicted"], test_results["Residual"], alpha=0.65)
    ax.axhline(0, linestyle="--")
    ax.set_title("Residual Plot")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Residual")
    return fig


def plot_bar(df_plot: pd.DataFrame, title: str, x: str = "Importance", y: str = "Feature"):
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.barh(df_plot[y], df_plot[x])
    ax.set_title(title)
    ax.set_xlabel(x)
    ax.set_ylabel("")
    ax.invert_yaxis()
    return fig


def plot_histogram(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(df[TARGET], bins=25)
    ax.set_title("Crop Yield Distribution")
    ax.set_xlabel("Crop Yield")
    ax.set_ylabel("Frequency")
    return fig


# ---------------------------
# LOAD ASSETS
# ---------------------------
df = load_data()
model, metrics, feat_imp_df, perm_df, test_results, X_train, X_test, y_train, y_test = train_or_load_model(df)

# ---------------------------
# SIDEBAR
# ---------------------------
st.sidebar.title("Control Center")
st.sidebar.markdown("**Elite Crop Yield Prediction App**")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Single Prediction", "Batch Prediction", "Model Intelligence", "Report Center"],
)

st.sidebar.markdown("---")
st.sidebar.caption("Created by Powell Andile Ndlovu Data Analyst")
st.sidebar.caption("Built with Streamlit + XGBoost")

# ---------------------------
# HERO
# ---------------------------
st.markdown(
    """
    <div class='hero'>
        <h1>Elite Crop Yield Prediction App</h1>
        <p>High-end predictive analytics experience for agricultural performance modelling using XGBoost regression, diagnostic analytics, and export-ready reporting.</p>
        <div class='brand-badge'>Created by Powell Andile Ndlovu Data Analyst</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------
# OVERVIEW
# ---------------------------
if page == "Overview":
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Rows in Dataset", f"{len(df):,}")
    with c2:
        metric_card("RMSE", f"{metrics['RMSE']:.2f}")
    with c3:
        metric_card("MAE", f"{metrics['MAE']:.2f}")
    with c4:
        metric_card("R²", f"{metrics['R2']:.3f}")

    left, right = st.columns([1.1, 0.9])
    with left:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.subheader("Dataset Preview")
        st.dataframe(df.head(20), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        fig1 = plot_actual_vs_pred(test_results)
        st.pyplot(fig1, use_container_width=True)

    with right:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.subheader("Feature Summary")
        st.dataframe(df.describe().T, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        fig2 = plot_histogram(df)
        st.pyplot(fig2, use_container_width=True)

    st.info(
        "This app is suitable for portfolio presentation, teaching demos, and synthetic modelling workflows. Do not confuse strong predictive fit here with field-validated agronomic truth."
    )

# ---------------------------
# SINGLE PREDICTION
# ---------------------------
elif page == "Single Prediction":
    st.subheader("Single Farm Prediction")
    st.markdown("Use realistic values to estimate crop yield for a farm scenario.")

    col1, col2, col3 = st.columns(3)
    with col1:
        rainfall = st.slider("Rainfall (mm)", 500, 2000, 1200)
        soil = st.slider("Soil Quality Index", 1, 10, 6)
    with col2:
        farm_size = st.slider("Farm Size (hectares)", 10, 1000, 250)
        sunlight = st.slider("Sunlight Hours", 4, 12, 8)
    with col3:
        fertilizer = st.slider("Fertilizer (kg/hectare)", 100, 3000, 1500)
        strategy = st.selectbox(
            "Farm Strategy Profile",
            ["Balanced input", "Yield maximization", "Low-input sustainability"],
        )

    if strategy == "Yield maximization":
        fertilizer = max(fertilizer, 2200)
        soil = max(soil, 7)
    elif strategy == "Low-input sustainability":
        fertilizer = min(fertilizer, 900)

    input_df = pd.DataFrame(
        [{
            "rainfall_mm": rainfall,
            "soil_quality_index": soil,
            "farm_size_hectares": farm_size,
            "sunlight_hours": sunlight,
            "fertilizer_kg": fertilizer,
        }]
    )

    pred = float(model.predict(input_df)[0])

    a, b = st.columns([1.1, 0.9])
    with a:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.subheader("Prediction Result")
        st.metric("Predicted Crop Yield", f"{pred:.2f}")
        st.dataframe(input_df, use_container_width=True)
        if pred >= df[TARGET].quantile(0.75):
            st.success("This scenario projects into the upper-yield band of the synthetic dataset.")
        elif pred <= df[TARGET].quantile(0.25):
            st.warning("This scenario projects into the lower-yield band. Your inputs are likely constraining performance.")
        else:
            st.info("This scenario sits in the mid-range of expected yield in the synthetic dataset.")
        st.markdown("</div>", unsafe_allow_html=True)

    with b:
        contribution_view = pd.DataFrame(
            {
                "Feature": FEATURES,
                "Input Value": input_df.iloc[0].values,
                "Dataset Mean": df[FEATURES].mean().values,
            }
        )
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.subheader("Scenario Context")
        st.dataframe(contribution_view, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    pred_csv = input_df.copy()
    pred_csv["predicted_crop_yield"] = pred
    st.download_button(
        "Download Single Prediction CSV",
        data=pred_csv.to_csv(index=False).encode("utf-8"),
        file_name="single_crop_yield_prediction.csv",
        mime="text/csv",
    )

# ---------------------------
# BATCH PREDICTION
# ---------------------------
elif page == "Batch Prediction":
    st.subheader("Batch Prediction Studio")
    st.markdown("Upload a CSV with the five required predictor columns for bulk forecasting.")

    st.code(
        "rainfall_mm,soil_quality_index,farm_size_hectares,sunlight_hours,fertilizer_kg",
        language="text",
    )

    uploaded = st.file_uploader("Upload CSV for batch prediction", type=["csv"])

    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        missing = [c for c in FEATURES if c not in batch_df.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            batch_pred = batch_df.copy()
            batch_pred["predicted_crop_yield"] = model.predict(batch_df[FEATURES])
            st.success("Predictions complete.")
            st.dataframe(batch_pred.head(25), use_container_width=True)

            st.download_button(
                "Download Batch Predictions CSV",
                data=batch_pred.to_csv(index=False).encode("utf-8"),
                file_name="batch_crop_yield_predictions.csv",
                mime="text/csv",
            )

            excel_bytes = to_excel_bytes({"predictions": batch_pred})
            st.download_button(
                "Download Batch Predictions Excel",
                data=excel_bytes,
                file_name="batch_crop_yield_predictions.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
    else:
        template_df = df[FEATURES].head(15)
        st.download_button(
            "Download Batch Template CSV",
            data=template_df.to_csv(index=False).encode("utf-8"),
            file_name="batch_template_crop_yield.csv",
            mime="text/csv",
        )

# ---------------------------
# MODEL INTELLIGENCE
# ---------------------------
elif page == "Model Intelligence":
    st.subheader("Model Intelligence")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("### XGBoost Feature Importance")
        st.dataframe(feat_imp_df, use_container_width=True)
        fig3 = plot_bar(feat_imp_df, "XGBoost Feature Importance")
        st.pyplot(fig3, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("### Permutation Importance")
        st.dataframe(perm_df, use_container_width=True)
        fig4 = plot_bar(perm_df, "Permutation Importance")
        st.pyplot(fig4, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    d1, d2 = st.columns(2)
    with d1:
        fig5 = plot_actual_vs_pred(test_results)
        st.pyplot(fig5, use_container_width=True)
    with d2:
        fig6 = plot_residuals(test_results)
        st.pyplot(fig6, use_container_width=True)

    st.markdown("### Interpretation")
    st.write(
        "Permutation importance is the tougher test here because it checks how much performance drops when a feature is disrupted. If XGBoost importance and permutation importance disagree, trust permutation more for interpretive caution."
    )

# ---------------------------
# REPORT CENTER
# ---------------------------
else:
    st.subheader("Report Center")
    st.markdown("Export portfolio-ready outputs.")

    report_html = build_html_report(metrics, feat_imp_df, perm_df)
    st.download_button(
        "Download HTML Performance Report",
        data=report_html,
        file_name="elite_crop_yield_report.html",
        mime="text/html",
    )

    model_bytes = io.BytesIO()
    joblib.dump(model, model_bytes)
    model_bytes.seek(0)
    st.download_button(
        "Download Trained Model (.joblib)",
        data=model_bytes,
        file_name="elite_crop_yield_xgb.joblib",
        mime="application/octet-stream",
    )

    workbook_bytes = to_excel_bytes(
        {
            "test_results": test_results,
            "feature_importance": feat_imp_df,
            "permutation_importance": perm_df,
        }
    )
    st.download_button(
        "Download Analysis Workbook (.xlsx)",
        data=workbook_bytes,
        file_name="crop_yield_analysis_outputs.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.markdown("### Download Project Files")
    st.caption("Use the conversation file links to download the app package directly.")

st.markdown("---")
st.caption("Created by Powell Andile Ndlovu Data Analyst | Portfolio-ready Streamlit application")
