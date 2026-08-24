from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "energy_efficiency_lasso.joblib"
META_PATH = ROOT / "models" / "deployment_metadata.json"
DATA_AUDIT_PATH = ROOT / "outputs" / "data_audit.json"
HOLDOUT_PATH = ROOT / "outputs" / "holdout_results.csv"
CV_PATH = ROOT / "outputs" / "repeated_cv_results.csv"
ABLATION_PATH = ROOT / "outputs" / "feature_ablation_results.csv"
ACTUAL_PRED_FIGURE = ROOT / "outputs" / "figures" / "best_model_actual_vs_predicted.png"
STABILITY_FIGURE = ROOT / "outputs" / "figures" / "lasso_feature_stability.png"
LEARNING_CURVE_FIGURE = ROOT / "outputs" / "figures" / "learning_curve.png"


st.set_page_config(
    page_title="Regularization & Energy Efficiency",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Presentation only. No dynamic HTML blocks are used below.
st.markdown(
    """
    <style>
    :root{
        --bg:#111111;
        --panel:#181818;
        --panel2:#222222;
        --line:#3b3b38;
        --yellow:#ffc400;
        --yellow2:#ffe06a;
        --white:#f2f1ec;
        --muted:#9d9b94;
    }

    html,body,[class*="css"]{
        font-family:Inter,"Segoe UI",Arial,sans-serif!important;
    }

    .stApp{
        overflow-x:hidden;
        color:var(--white);
        background:
            linear-gradient(117deg,transparent 0 83%,rgba(255,196,0,.04) 83% 83.5%,transparent 83.5%),
            var(--bg);
    }

    [data-testid="stHeader"]{
        visibility:hidden!important;
        height:0!important;
        min-height:0!important;
    }

    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"]{
        display:none!important;
    }

    #MainMenu,footer{
        visibility:hidden!important;
    }

    [data-testid="stAppViewContainer"]>.main .block-container{
        max-width:1180px;
        padding-top:1.4rem;
        padding-bottom:4rem;
    }

    /* authored top line */
    div[data-testid="stMarkdownContainer"] p{
        line-height:1.65;
    }

    h1{
        color:var(--white)!important;
        font-size:clamp(54px,7vw,88px)!important;
        line-height:.90!important;
        letter-spacing:-.065em!important;
        font-weight:850!important;
        text-transform:uppercase;
        margin-top:.2rem!important;
        margin-bottom:1.2rem!important;
    }

    h1 strong{
        color:var(--yellow)!important;
    }

    h2{
        color:var(--white)!important;
        font-size:34px!important;
        line-height:1!important;
        letter-spacing:-.035em!important;
        text-transform:uppercase;
        border-top:1px solid var(--line);
        padding-top:22px;
        margin-top:46px!important;
    }

    h3{
        color:var(--yellow)!important;
        letter-spacing:-.02em!important;
    }

    hr{
        border-color:var(--line)!important;
        margin:20px 0 24px!important;
    }

    div[data-testid="stCaptionContainer"]{
        color:var(--muted)!important;
    }

    /* metrics as flat industrial stats, not cards */
    div[data-testid="stMetric"]{
        background:transparent!important;
        border-top:2px solid var(--yellow)!important;
        border-bottom:1px solid var(--line)!important;
        padding:13px 3px 15px!important;
    }

    div[data-testid="stMetricLabel"]{
        color:var(--muted)!important;
        text-transform:uppercase!important;
        letter-spacing:.08em!important;
        font-size:10px!important;
    }

    div[data-testid="stMetricValue"]{
        color:var(--white)!important;
        font-weight:850!important;
        letter-spacing:-.04em!important;
    }

    /* tables */
    div[data-testid="stDataFrame"]{
        border-top:3px solid var(--yellow)!important;
        border-radius:0!important;
        background:var(--panel)!important;
    }

    /* figures */
    div[data-testid="stPyplot"]{
        background:var(--panel)!important;
        border-top:3px solid var(--yellow)!important;
        padding:8px!important;
    }

    /* predictor form */
    div[data-testid="stForm"]{
        background:var(--panel)!important;
        border:1px solid var(--line)!important;
        border-top:3px solid var(--yellow)!important;
        border-radius:0!important;
        padding:18px!important;
    }

    label{
        color:var(--white)!important;
        font-size:12px!important;
        font-weight:650!important;
    }

    div[data-testid="stNumberInput"] input{
        background:#262626!important;
        color:#ffffff!important;
        -webkit-text-fill-color:#ffffff!important;
        opacity:1!important;
        border:1px solid #50504c!important;
        border-radius:0!important;
        box-shadow:none!important;
        font-weight:700!important;
    }

    div[data-testid="stNumberInput"] button{
        background:#262626!important;
        color:#ffffff!important;
        border-color:#50504c!important;
        border-radius:0!important;
    }

    div[data-testid="stNumberInput"] button svg{
        fill:#ffffff!important;
        color:#ffffff!important;
    }

    div[data-baseweb="select"]>div{
        background:#262626!important;
        color:#ffffff!important;
        border:1px solid #50504c!important;
        border-radius:0!important;
        box-shadow:none!important;
    }

    div[data-baseweb="select"] span{
        color:#ffffff!important;
    }

    .stButton>button,
    .stFormSubmitButton>button{
        min-height:46px;
        border-radius:0!important;
        background:var(--yellow)!important;
        color:#111111!important;
        border:1px solid var(--yellow)!important;
        font-weight:900!important;
        text-transform:uppercase!important;
        letter-spacing:.06em!important;
        font-size:10px!important;
    }

    .stButton>button:hover,
    .stFormSubmitButton>button:hover{
        background:#ffffff!important;
        border-color:#ffffff!important;
        color:#111111!important;
    }

    div[data-testid="stExpander"]{
        border:1px solid var(--line)!important;
        border-radius:0!important;
        background:var(--panel)!important;
    }

    /* make the first author line feel like a technical masthead */
    .author-line{
        color:var(--muted);
        font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
        font-size:11px;
        letter-spacing:.09em;
        text-transform:uppercase;
        border-top:3px solid var(--white);
        border-bottom:1px solid var(--line);
        padding:13px 0;
        margin-bottom:25px;
    }

    @media(max-width:850px){
        h1{font-size:52px!important}
        h2{font-size:29px!important}
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Load project artifacts ----------
required = [
    MODEL_PATH,
    META_PATH,
    DATA_AUDIT_PATH,
    HOLDOUT_PATH,
    CV_PATH,
    ABLATION_PATH,
    ACTUAL_PRED_FIGURE,
    STABILITY_FIGURE,
    LEARNING_CURVE_FIGURE,
]
missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
if missing:
    st.error("Missing project files:\n- " + "\n- ".join(missing))
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_tables():
    return {
        "meta": json.loads(META_PATH.read_text(encoding="utf-8")),
        "data_audit": json.loads(DATA_AUDIT_PATH.read_text(encoding="utf-8")),
        "holdout": pd.read_csv(HOLDOUT_PATH),
        "cv": pd.read_csv(CV_PATH),
        "ablation": pd.read_csv(ABLATION_PATH),
    }


model = load_model()
tables = load_tables()

meta = tables["meta"]
data_audit = tables["data_audit"]
holdout = tables["holdout"]
cv = tables["cv"]
ablation = tables["ablation"]

best = holdout.sort_values("test_rmse").iloc[0]
cv_best = cv.sort_values("cv_test_rmse_mean").iloc[0]


# ---------- Matplotlib look ----------
PLOT_BG = "#181818"
PLOT_YELLOW = "#ffc400"
PLOT_YELLOW_2 = "#ffe06a"
PLOT_WHITE = "#f2f1ec"
PLOT_GREY = "#9d9b94"
PLOT_GRID = "#3b3b38"


def prepare_ax(ax):
    ax.set_facecolor(PLOT_BG)
    ax.tick_params(colors=PLOT_GREY, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(PLOT_GRID)
    ax.xaxis.label.set_color(PLOT_GREY)
    ax.yaxis.label.set_color(PLOT_GREY)
    ax.title.set_color(PLOT_WHITE)
    ax.grid(axis="y", color=PLOT_GRID, alpha=.45, linewidth=.7)


def model_comparison_figure():
    ranked = holdout.sort_values("test_rmse", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5.4))
    fig.patch.set_facecolor(PLOT_BG)
    ypos = np.arange(len(ranked))
    ax.barh(ypos, ranked["test_rmse"], color=PLOT_YELLOW, height=.55)
    ax.set_yticks(ypos, ranked["model"])
    ax.invert_yaxis()
    ax.set_xlabel("Holdout RMSE — lower is better")
    ax.set_title("HOLDOUT ERROR / MODEL COMPARISON", loc="left", fontweight="bold")
    for y, value in zip(ypos, ranked["test_rmse"]):
        ax.text(value + .05, y, f"{value:.2f}", va="center", color=PLOT_WHITE, fontsize=9)
    prepare_ax(ax)
    fig.tight_layout()
    return fig


# ---------- Header ----------
st.markdown(
    '<div class="author-line">Aimrane Mejhoudi / Machine Learning / Master D3SI · S1</div>',
    unsafe_allow_html=True,
)

st.markdown("# REGULARIZATION\n# UNDER **NOISE.**")
st.write(
    "Energy-efficiency regression study comparing Linear Regression, Ridge, Lasso, "
    "ElasticNet and a constrained Decision Tree. The central question is simple: "
    "which strategy generalizes best when the dataset is small and contains irrelevant inputs?"
)
st.caption(
    "The interface is a presentation layer built from the saved model, metrics and figures. "
    "The raw academic CSV is not required to run the public demo."
)

# ---------- Summary ----------
m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    st.metric("Rows", f"{data_audit['rows']:,}")
with m2:
    st.metric("Predictors", data_audit["features"])
with m3:
    st.metric("Synthetic noise", data_audit["noise_features"])
with m4:
    st.metric("Best holdout", best["model"])
with m5:
    st.metric("Test R²", f"{best['test_r2']:.3f}")

# ---------- 01 ----------
st.markdown("## 01 — Model comparison")
st.write(
    "All models are evaluated on the same 80/20 holdout split. "
    "RMSE is the main error measure here: lower values are better."
)

left, right = st.columns([1.55, .45], gap="large")
with left:
    fig = model_comparison_figure()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with right:
    st.metric("Holdout winner", best["model"])
    st.metric("Holdout RMSE", f"{best['test_rmse']:.2f}")
    st.metric("Holdout R²", f"{best['test_r2']:.3f}")
    st.metric("Repeated-CV winner", cv_best["model"])

st.caption(
    "Interpretation: the leading regularized linear models remain close across holdout "
    "and repeated cross-validation. The conclusion is about generalization, not only training fit."
)

# ---------- 02 ----------
st.markdown("## 02 — Noise ablation")
st.write(
    "The deployment Lasso uses only the 13 interpretable building/environment variables. "
    "The comparison below checks whether adding the ten synthetic noise variables improves the holdout result."
)

ablation_view = ablation[
    ["feature_set", "n_features", "test_rmse", "test_mae", "test_r2"]
].copy()
ablation_view.columns = ["Feature set", "Inputs", "RMSE", "MAE", "R²"]
ablation_view["RMSE"] = ablation_view["RMSE"].round(3)
ablation_view["MAE"] = ablation_view["MAE"].round(3)
ablation_view["R²"] = ablation_view["R²"].round(4)

st.dataframe(
    ablation_view,
    hide_index=True,
    use_container_width=True,
)

delta = float(
    ablation.loc[ablation["n_features"].idxmax(), "test_rmse"]
    - ablation.loc[ablation["n_features"].idxmin(), "test_rmse"]
)
st.caption(
    f"Adding the 10 synthetic noise variables changes RMSE by only {delta:+.3f}; "
    "the smaller feature set stays simpler and slightly better on this holdout."
)

# ---------- 03 ----------
st.markdown("## 03 — Diagnostics")
st.write(
    "Four views are used instead of relying on one score: model ranking, prediction alignment, "
    "feature-selection stability and the deployment model learning curve."
)

c1, c2 = st.columns(2, gap="medium")
with c1:
    st.image(
        ACTUAL_PRED_FIGURE,
        caption="Holdout predictions from the stored evaluation run.",
        use_container_width=True,
    )
with c2:
    st.image(
        STABILITY_FIGURE,
        caption="Feature-selection frequency across 120 bootstrap samples.",
        use_container_width=True,
    )

st.image(
    LEARNING_CURVE_FIGURE,
    caption="Training and validation RMSE for the deployment Lasso model.",
    use_container_width=True,
)

# ---------- 04 ----------
st.markdown("## 04 — Prediction")
st.write(
    "The interactive estimate uses the saved Lasso model and the same 13 interpretable features "
    "used by the deployment experiment. Synthetic noise variables are not part of the input form."
)

form_col, result_col = st.columns([1.35, .65], gap="large")

with form_col:
    with st.form("prediction_form"):
        a, b = st.columns(2)
        with a:
            wall = st.number_input("Wall area", value=350.0, step=1.0)
            roof = st.number_input("Roof area", value=210.0, step=1.0)
            window = st.number_input("Window area", value=45.0, step=1.0)
            height = st.number_input("Overall height", value=4.0, step=.1)

        with b:
            temp = st.number_input("Outdoor temperature", value=15.0, step=.5)
            humidity = st.number_input("Humidity", value=55.0, step=1.0)
            orientation = st.selectbox(
                "Orientation",
                ["East", "North", "South", "West"],
            )
            glazing = st.selectbox(
                "Glazing type",
                ["Type_A", "Type_B", "Type_C"],
            )

        submitted = st.form_submit_button(
            "Estimate energy-efficiency rating",
            use_container_width=True,
        )

with result_col:
    st.metric("Saved model", "Lasso")
    st.metric("Deployment R²", f"{meta['test_r2']:.3f}")
    st.metric("Deployment RMSE", f"{meta['test_rmse']:.2f}")
    st.metric("Input features", len(meta["features"]))
    st.caption(
        "Model estimate only — not an official building-energy certification."
    )

if submitted:
    row = {
        "Wall_Area": wall,
        "Roof_Area": roof,
        "Window_Area": window,
        "Overall_Height": height,
        "Outdoor_Temperature": temp,
        "Humidity": humidity,
        "Orientation_East": int(orientation == "East"),
        "Orientation_North": int(orientation == "North"),
        "Orientation_South": int(orientation == "South"),
        "Orientation_West": int(orientation == "West"),
        "Glazing_Type_Type_A": int(glazing == "Type_A"),
        "Glazing_Type_Type_B": int(glazing == "Type_B"),
        "Glazing_Type_Type_C": int(glazing == "Type_C"),
    }

    input_frame = pd.DataFrame([row])[meta["features"]]
    prediction = float(model.predict(input_frame)[0])

    st.success(f"Predicted Energy Efficiency Rating: {prediction:.2f}")

# ---------- Notes ----------
with st.expander("Methodology and dataset notes"):
    st.write(
        "Regression evaluation uses MAE, RMSE, MSE and R². "
        "ROC/AUC appears only in the separate classification extension because it is not a regression metric."
    )
    st.write(
        "The submitted CSV and original notebook contain 200 rows and 24 columns "
        "(23 predictors + target), including 10 synthetic noise features. "
        "The accompanying article states 768 samples with 8 features, so the discrepancy is documented rather than hidden."
    )

st.divider()
st.caption(
    "Aimrane Mejhoudi · Regularization & Energy Efficiency · Linear / Ridge / Lasso / ElasticNet / Decision Tree"
)
