
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


FEATURES = [
    "VehicleCount",
    "AverageSpeed",
    "RoadOccupancy",
    "Temperature",
    "Rainfall",
    "Hour",
    "DayOfWeek",
    "IsWeekend",
    "PreviousVehicleCount",
]
TARGET = "CongestionLevel"

# Bright, punchy palette used everywhere (charts + UI)
PALETTE = {
    "coral": "#FF5D8F",
    "orange": "#FF9F40",
    "yellow": "#FFD93D",
    "teal": "#12D6C4",
    "blue": "#3A86FF",
    "purple": "#8B5CF6",
    "green": "#2ECC71",
}
LEVEL_COLORS = {"Low": "#2ECC71", "Medium": "#FFB020", "High": "#FF4D6D"}
CHART_SEQUENCE = ["#FF5D8F", "#3A86FF", "#FFD93D", "#12D6C4", "#8B5CF6", "#FF9F40", "#2ECC71"]


st.set_page_config(
    page_title="Urban Traffic Intelligence",
    page_icon="🚦",
    layout="wide",
)


def generate_demo_data(n=2500, seed=42):
    """Generate realistic-looking synthetic smart-city traffic data."""
    rng = np.random.default_rng(seed)

    start = pd.Timestamp("2026-01-01")
    timestamps = start + pd.to_timedelta(
        rng.integers(0, 180 * 24 * 60, n), unit="m"
    )
    timestamps = pd.Series(timestamps).dt.floor("h")

    hour = timestamps.dt.hour.to_numpy()
    day_of_week = timestamps.dt.dayofweek.to_numpy()
    weekend = (day_of_week >= 5).astype(int)

    morning_peak = np.exp(-((hour - 8) / 2.2) ** 2)
    evening_peak = np.exp(-((hour - 18) / 2.5) ** 2)
    peak_factor = morning_peak + evening_peak

    base_vehicles = 180 + 300 * peak_factor - 45 * weekend
    vehicle_count = np.maximum(
        base_vehicles + rng.normal(0, 45, n), 25
    )

    average_speed = (
        55
        - 0.045 * vehicle_count
        + rng.normal(0, 5, n)
        - 5 * weekend
    ).clip(12, 70)

    road_occupancy = (
        0.08
        + vehicle_count / 1800
        + rng.normal(0, 0.025, n)
    ).clip(0.03, 0.95)

    temperature = rng.normal(27, 6, n).clip(10, 45)
    rainfall = np.where(
        rng.random(n) < 0.18,
        rng.gamma(2.0, 3.0, n),
        0,
    ).clip(0, 30)

    weather = np.where(
        rainfall > 8,
        "Rainy",
        np.where(rainfall > 0, "Cloudy", "Clear"),
    )

    previous_vehicle_count = np.roll(vehicle_count, 1)
    previous_vehicle_count[0] = vehicle_count[0]

    congestion_score = (
        0.012 * vehicle_count
        - 0.08 * average_speed
        + 3.0 * road_occupancy
        + 0.05 * rainfall
        + 0.35 * peak_factor
        + rng.normal(0, 0.8, n)
    )

    congestion_level = pd.cut(
        congestion_score,
        bins=[-np.inf, 3.5, 6.5, np.inf],
        labels=["Low", "Medium", "High"],
    ).astype(str)

    return pd.DataFrame(
        {
            "DateTime": timestamps,
            "VehicleCount": vehicle_count.round(0),
            "AverageSpeed": average_speed.round(1),
            "RoadOccupancy": road_occupancy.round(3),
            "Weather": weather,
            "Temperature": temperature.round(1),
            "Rainfall": rainfall.round(1),
            "PreviousVehicleCount": previous_vehicle_count.round(0),
            "CongestionLevel": congestion_level,
        }
    )


def clean_data(df):
    df = df.copy()

    aliases = {
        "datetime": "DateTime",
        "date": "DateTime",
        "timestamp": "DateTime",
        "vehiclecount": "VehicleCount",
        "vehicles": "VehicleCount",
        "vehicle_count": "VehicleCount",
        "averagespeed": "AverageSpeed",
        "speed": "AverageSpeed",
        "roadoccupancy": "RoadOccupancy",
        "occupancy": "RoadOccupancy",
        "weather": "Weather",
        "temperature": "Temperature",
        "rainfall": "Rainfall",
        "previousvehiclecount": "PreviousVehicleCount",
        "previous_traffic": "PreviousVehicleCount",
        "congestionlevel": "CongestionLevel",
        "congestion": "CongestionLevel",
    }

    normalized = {
        c: str(c).strip().lower().replace(" ", "").replace("-", "").replace("_", "")
        for c in df.columns
    }
    rename = {}
    for original, normalized_name in normalized.items():
        if normalized_name in aliases:
            rename[original] = aliases[normalized_name]

    df = df.rename(columns=rename)

    required = [
        "DateTime",
        "VehicleCount",
        "AverageSpeed",
        "RoadOccupancy",
        "Weather",
        "PreviousVehicleCount",
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    df["DateTime"] = pd.to_datetime(df["DateTime"], errors="coerce")

    numeric_cols = [
        "VehicleCount",
        "AverageSpeed",
        "RoadOccupancy",
        "Temperature",
        "Rainfall",
        "PreviousVehicleCount",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "Temperature" not in df.columns:
        df["Temperature"] = 25.0
    if "Rainfall" not in df.columns:
        df["Rainfall"] = 0.0

    # If the target is absent, derive it from traffic conditions.
    if "CongestionLevel" not in df.columns:
        score = (
            0.012 * df["VehicleCount"]
            - 0.08 * df["AverageSpeed"]
            + 3.0 * df["RoadOccupancy"]
            + 0.05 * df["Rainfall"]
        )
        df["CongestionLevel"] = pd.cut(
            score,
            bins=[-np.inf, 3.5, 6.5, np.inf],
            labels=["Low", "Medium", "High"],
        ).astype(str)

    df = df.dropna(subset=required + ["CongestionLevel"]).drop_duplicates()

    df["CongestionLevel"] = (
        df["CongestionLevel"]
        .astype(str)
        .str.strip()
        .str.title()
        .replace(
            {
                "Low Congestion": "Low",
                "Medium Congestion": "Medium",
                "High Congestion": "High",
            }
        )
    )

    df = df[df["CongestionLevel"].isin(["Low", "Medium", "High"])].copy()
    df = df.reset_index(drop=True)
    return df


def add_time_features(df):
    df = df.copy()
    df["Hour"] = df["DateTime"].dt.hour
    df["DayOfWeek"] = df["DateTime"].dt.dayofweek
    df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)
    df["Month"] = df["DateTime"].dt.month
    df["DayName"] = df["DateTime"].dt.day_name()
    return df


@st.cache_resource
def train_model(df):
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=180,
                    max_depth=10,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, average="weighted", zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, average="weighted", zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, average="weighted", zero_division=0
        ),
    }

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=["Low", "Medium", "High"],
    )

    importances = pd.Series(
        model.named_steps["classifier"].feature_importances_,
        index=FEATURES,
    ).sort_values(ascending=False)

    return model, metrics, cm, importances


# --------------------------------------------------------------------------
# STYLE — bright, colorful, glassy-on-light theme
# --------------------------------------------------------------------------
def inject_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800;900&family=Manrope:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] { font-family: 'Manrope', sans-serif; }

        .stApp {
            background:
                radial-gradient(circle at 8% 8%, rgba(255,93,143,.16), transparent 32%),
                radial-gradient(circle at 92% 0%, rgba(58,134,255,.16), transparent 34%),
                radial-gradient(circle at 50% 100%, rgba(18,214,196,.14), transparent 36%),
                #FFF9F3;
            color: #1F2333;
        }

        .block-container {
            max-width: 1480px;
            padding: 1.6rem 2.6rem 4rem;
        }

        /* Hero */
        .hero {
            padding: 34px 38px;
            border-radius: 30px;
            background: linear-gradient(120deg, #FF5D8F 0%, #FF9F40 32%, #8B5CF6 68%, #3A86FF 100%);
            box-shadow: 0 25px 60px rgba(255,93,143,.28);
            position: relative;
            overflow: hidden;
        }
        .hero::after {
            content: "";
            position: absolute; inset: 0;
            background: radial-gradient(circle at 85% 20%, rgba(255,255,255,.25), transparent 45%);
        }
        .eyebrow {
            color: #FFFFFF;
            background: rgba(255,255,255,.22);
            display: inline-block;
            padding: 5px 14px;
            border-radius: 999px;
            font-size: .72rem;
            letter-spacing: .18em;
            font-weight: 800;
            text-transform: uppercase;
        }
        .hero h1 {
            margin: 14px 0 8px;
            font-family: 'Outfit', sans-serif;
            font-weight: 900;
            font-size: clamp(2.2rem, 4vw, 3.9rem);
            line-height: 1.02;
            letter-spacing: -.03em;
            color: #FFFFFF;
            text-shadow: 0 6px 30px rgba(0,0,0,.12);
        }
        .hero p {
            color: rgba(255,255,255,.92);
            max-width: 760px;
            margin: 6px 0 0;
            font-size: 1.02rem;
        }
        .status {
            display:inline-flex;
            align-items:center;
            gap:6px;
            padding:8px 14px;
            border-radius:999px;
            background: rgba(255,255,255,.22);
            border: 1px solid rgba(255,255,255,.4);
            color:#FFFFFF;
            font-size:.78rem;
            font-weight:800;
            letter-spacing:.03em;
        }
        .status .dot {
            width:8px; height:8px; border-radius:50%;
            background:#2ECC71;
            box-shadow: 0 0 0 4px rgba(46,204,113,.35);
        }

        h2, h3 { font-family: 'Outfit', sans-serif !important; font-weight: 800 !important; color: #1F2333; }

        /* Metric cards */
        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #FFE1EC;
            border-left: 6px solid #FF5D8F;
            border-radius: 20px;
            padding: 18px 20px;
            min-height: 108px;
            box-shadow: 0 12px 28px rgba(31,35,51,.06);
        }
        div[data-testid="stMetricLabel"] { color: #8A8FA3 !important; font-weight: 700 !important; letter-spacing: .04em; }
        div[data-testid="stMetricValue"] {
            color: #1F2333 !important;
            font-family: 'Outfit', sans-serif !important;
            font-weight: 800 !important;
        }
        div[data-testid="column"]:nth-of-type(4n+1) div[data-testid="stMetric"] { border-left-color: #FF5D8F; }
        div[data-testid="column"]:nth-of-type(4n+2) div[data-testid="stMetric"] { border-left-color: #3A86FF; }
        div[data-testid="column"]:nth-of-type(4n+3) div[data-testid="stMetric"] { border-left-color: #FFB020; }
        div[data-testid="column"]:nth-of-type(4n+4) div[data-testid="stMetric"] { border-left-color: #12D6C4; }

        /* Tabs */
        button[data-baseweb="tab"] {
            font-family: 'Outfit', sans-serif;
            font-weight: 700;
            border-radius: 14px 14px 0 0 !important;
            color: #6C7186 !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #FF5D8F !important;
            background: #FFFFFF !important;
        }
        div[data-baseweb="tab-list"] {
            gap: 6px;
            border-bottom: 2px solid #FFE1EC;
        }
        div[data-baseweb="tab-highlight"] { background-color: #FF5D8F !important; height: 3px; }

        /* Panels / dataframe */
        [data-testid="stDataFrame"] {
            border-radius: 18px;
            overflow: hidden;
            border: 1px solid #FFE1EC;
        }

        /* Buttons */
        .stButton > button {
            background: linear-gradient(120deg, #FF5D8F, #8B5CF6);
            color: #FFFFFF;
            font-family: 'Outfit', sans-serif;
            font-weight: 800;
            border: none;
            border-radius: 999px;
            padding: 12px 20px;
            box-shadow: 0 14px 30px rgba(255,93,143,.35);
            transition: transform .12s ease;
        }
        .stButton > button:hover {
            transform: translateY(-2px) scale(1.01);
            box-shadow: 0 18px 36px rgba(139,92,246,.4);
        }

        /* Number inputs */
        div[data-testid="stNumberInput"] input {
            border-radius: 12px !important;
            border: 1.5px solid #FFE1EC !important;
        }

        /* Alerts */
        div[data-testid="stAlert"] { border-radius: 16px; font-weight: 600; }

        hr { border-color: #FFE1EC; }

        /* ---- Floating / motion accents ---- */
        @keyframes floaty {
            0%   { transform: translateY(0px) rotate(0deg); }
            50%  { transform: translateY(-10px) rotate(3deg); }
            100% { transform: translateY(0px) rotate(0deg); }
        }
        @keyframes drift {
            0%   { background-position: 0% 50%; }
            50%  { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }
        @keyframes popIn {
            0%   { opacity: 0; transform: translateY(14px) scale(.97); }
            100% { opacity: 1; transform: translateY(0) scale(1); }
        }

        .hero {
            background-size: 220% 220% !important;
            animation: drift 14s ease infinite;
        }
        .float-icon { display: inline-block; animation: floaty 4.5s ease-in-out infinite; }
        .float-icon.delay1 { animation-delay: .6s; }
        .float-icon.delay2 { animation-delay: 1.2s; }
        .float-icon.delay3 { animation-delay: 1.8s; }

        div[data-testid="stMetric"] {
            animation: popIn .5s ease both;
            transition: transform .18s ease, box-shadow .18s ease;
        }
        div[data-testid="stMetric"]:hover {
            transform: translateY(-6px) scale(1.015);
            box-shadow: 0 20px 40px rgba(255,93,143,.18);
        }

        /* Centered upload panel */
        .upload-card {
            background: #FFFFFF;
            border: 1.5px dashed #FFB4CB;
            border-radius: 26px;
            padding: 26px 30px;
            text-align: center;
            box-shadow: 0 16px 40px rgba(255,93,143,.10);
            animation: popIn .6s ease both;
            transition: border-color .2s ease, transform .2s ease;
        }
        .upload-card:hover {
            border-color: #FF5D8F;
            transform: translateY(-3px);
        }
        .upload-card [data-testid="stFileUploaderDropzone"] {
            background: #FFF6FA;
            border-radius: 16px;
            border: none !important;
        }

        .icon-badge {
            display:inline-flex; align-items:center; justify-content:center;
            width:44px; height:44px; border-radius:14px;
            font-size:1.4rem; margin-bottom:6px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def skyline_svg():
    """Decorative animated skyline + traffic-light SVG for the hero banner."""
    return """
    <svg viewBox="0 0 520 170" xmlns="http://www.w3.org/2000/svg" style="width:100%;max-width:480px;">
      <g opacity="0.92">
        <rect x="10" y="70" width="46" height="100" rx="6" fill="rgba(255,255,255,.22)"/>
        <rect x="64" y="40" width="40" height="130" rx="6" fill="rgba(255,255,255,.30)"/>
        <rect x="112" y="90" width="34" height="80" rx="6" fill="rgba(255,255,255,.18)"/>
        <rect x="154" y="20" width="46" height="150" rx="6" fill="rgba(255,255,255,.26)"/>
        <rect x="208" y="60" width="36" height="110" rx="6" fill="rgba(255,255,255,.20)"/>
        <g fill="#FFD93D" opacity="0.9">
          <rect x="20" y="82" width="8" height="8" rx="2"/>
          <rect x="34" y="82" width="8" height="8" rx="2"/>
          <rect x="20" y="98" width="8" height="8" rx="2"/>
          <rect x="76" y="55" width="8" height="8" rx="2"/>
          <rect x="90" y="55" width="8" height="8" rx="2"/>
          <rect x="76" y="75" width="8" height="8" rx="2"/>
          <rect x="166" y="35" width="8" height="8" rx="2"/>
          <rect x="180" y="35" width="8" height="8" rx="2"/>
          <rect x="166" y="55" width="8" height="8" rx="2"/>
        </g>
      </g>
      <rect x="0" y="170" width="520" height="0" />
      <line x1="0" y1="170" x2="520" y2="170" stroke="rgba(255,255,255,.5)" stroke-width="3"/>
      <g class="float-icon" style="transform-origin:480px 120px;">
        <rect x="470" y="60" width="14" height="60" rx="4" fill="rgba(255,255,255,.35)"/>
        <circle cx="477" cy="72" r="7" fill="#FF5D8F"/>
        <circle cx="477" cy="92" r="7" fill="#FFD93D"/>
        <circle cx="477" cy="112" r="7" fill="#2ECC71"/>
      </g>
      <g class="float-icon delay1" style="transform-origin:300px 150px;">
        <rect x="270" y="140" width="56" height="24" rx="8" fill="#FFFFFF"/>
        <circle cx="284" cy="166" r="7" fill="#1F2333"/>
        <circle cx="312" cy="166" r="7" fill="#1F2333"/>
        <rect x="278" y="128" width="16" height="14" rx="3" fill="#FFFFFF"/>
      </g>
      <g class="float-icon delay2" style="transform-origin:380px 145px;">
        <rect x="352" y="132" width="48" height="20" rx="7" fill="rgba(255,255,255,.85)"/>
        <circle cx="364" cy="154" r="6" fill="#1F2333"/>
        <circle cx="388" cy="154" r="6" fill="#1F2333"/>
      </g>
    </svg>
    """


def plotly_theme(fig, title=None):
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Manrope, sans-serif", color="#1F2333"),
        title=dict(text=title, font=dict(family="Outfit, sans-serif", size=18, color="#1F2333")) if title else None,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=50 if title else 10, b=10),
        hoverlabel=dict(bgcolor="white", font_family="Manrope"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor="#F3E6EC", zeroline=False)
    fig.update_yaxes(gridcolor="#F3E6EC", zeroline=False)
    return fig


inject_css()

st.markdown(
    """
    <div class="hero">
      <div style="display:flex; align-items:center; justify-content:space-between; gap:24px; flex-wrap:wrap;">
        <div style="flex:1; min-width:280px;">
          <div class="eyebrow">🚦 URBAN TRAFFIC INTELLIGENCE · LIVE</div>
          <h1>Predict. Route.<br>Decongest.</h1>
          <p>
            A bright, dynamic smart-city dashboard for traffic patterns,
            congestion prediction, peak-period detection and
            real-time traffic intelligence.
          </p>
          <div style="margin-top:18px" class="status"><span class="dot"></span> ANALYTICS ENGINE ONLINE</div>
        </div>
        <div style="flex:0 0 auto;">
    """
    + skyline_svg()
    + """
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")

_, mid, _ = st.columns([1, 2.2, 1])
with mid:
    st.markdown('<div class="upload-card">', unsafe_allow_html=True)
    st.markdown(
        '<div class="icon-badge" style="background:#FFE1EC;">📡</div>'
        '<div style="font-family:\'Outfit\';font-weight:800;font-size:1.05rem;color:#1F2333;">'
        'Drop your traffic data stream</div>'
        '<div style="color:#8A8FA3;font-size:.85rem;margin-bottom:10px;">'
        'CSV with DateTime, VehicleCount, AverageSpeed, RoadOccupancy, Weather, PreviousVehicleCount'
        '<br>No file? Live demo data loads automatically.</div>',
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader("DATA STREAM · CSV", type=["csv"], label_visibility="collapsed")
    st.markdown('</div>', unsafe_allow_html=True)

st.write("")

try:
    if uploaded:
        raw = pd.read_csv(uploaded)
        df = clean_data(raw)
        source = "Uploaded CSV"
    else:
        df = generate_demo_data()
        source = "Synthetic demo data"
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

df = add_time_features(df)

if df[TARGET].nunique() < 2:
    st.error("CongestionLevel must contain at least two classes.")
    st.stop()

model, metrics, cm, importances = train_model(df)

st.markdown("### 🎛️ Command Overview")

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown('<div class="icon-badge float-icon" style="background:#FFE1EC;">🚗</div>', unsafe_allow_html=True)
    st.metric("DATA RECORDS", f"{len(df):,}")
with c2:
    st.markdown('<div class="icon-badge float-icon delay1" style="background:#E4EEFF;">⚡</div>', unsafe_allow_html=True)
    st.metric("AVG VEHICLES", f"{df['VehicleCount'].mean():.0f}")
with c3:
    st.markdown('<div class="icon-badge float-icon delay2" style="background:#FFF3D6;">🏎️</div>', unsafe_allow_html=True)
    st.metric("AVG SPEED", f"{df['AverageSpeed'].mean():.1f}")
with c4:
    st.markdown('<div class="icon-badge float-icon delay3" style="background:#E1FBF6;">🚨</div>', unsafe_allow_html=True)
    st.metric("HIGH CONGESTION", f"{(df[TARGET] == 'High').mean():.1%}")

st.caption(f"DATA SOURCE / {source.upper()}")

tab1, tab2, tab3 = st.tabs(
    ["📊 Traffic Analytics", "🤖 Model Intelligence", "🚦 Live Scanner"]
)

with tab1:
    st.subheader("📈 Traffic patterns")

    hourly = (
        df.groupby("Hour", as_index=False)
        .agg(
            VehicleCount=("VehicleCount", "mean"),
            AverageSpeed=("AverageSpeed", "mean"),
            RoadOccupancy=("RoadOccupancy", "mean"),
        )
    )

    fig_hourly = go.Figure()
    fig_hourly.add_trace(
        go.Scatter(
            x=hourly["Hour"], y=hourly["VehicleCount"],
            mode="lines+markers",
            line=dict(color=PALETTE["coral"], width=3, shape="spline"),
            marker=dict(size=7, color=PALETTE["coral"]),
            fill="tozeroy",
            fillcolor="rgba(255,93,143,.15)",
            name="Avg vehicles",
        )
    )
    fig_hourly.update_layout(xaxis_title="Hour of day", yaxis_title="Average vehicle count")
    plotly_theme(fig_hourly, "Hourly Traffic Pattern")
    st.plotly_chart(fig_hourly, use_container_width=True)

    daily = (
        df.groupby("DayName", as_index=False)["VehicleCount"]
        .mean()
        .set_index("DayName")
        .reindex(
            ["Monday", "Tuesday", "Wednesday", "Thursday",
             "Friday", "Saturday", "Sunday"]
        )
        .reset_index()
    )

    fig_daily = px.bar(
        daily, x="DayName", y="VehicleCount",
        color="DayName", color_discrete_sequence=CHART_SEQUENCE,
        text_auto=".0f",
    )
    fig_daily.update_traces(marker_line_width=0, textfont=dict(family="Outfit"))
    fig_daily.update_layout(xaxis_title="", yaxis_title="Average vehicle count", showlegend=False)
    plotly_theme(fig_daily, "Traffic Volume by Day")
    st.plotly_chart(fig_daily, use_container_width=True)

    peak = (
        df.groupby("Hour")
        .agg(
            VehicleCount=("VehicleCount", "mean"),
            Speed=("AverageSpeed", "mean"),
            Congestion=("CongestionLevel", lambda x: (x == "High").mean()),
        )
        .sort_values("VehicleCount", ascending=False)
        .head(5)
        .reset_index()
    )

    st.subheader("🔥 Peak traffic periods")
    st.dataframe(
        peak.style.background_gradient(subset=["VehicleCount"], cmap="OrRd")
        .background_gradient(subset=["Congestion"], cmap="RdPu")
        .format({"VehicleCount": "{:.0f}", "Speed": "{:.1f}", "Congestion": "{:.1%}"}),
        use_container_width=True,
    )

with tab2:
    st.subheader("🌲 Random Forest performance")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("ACCURACY", f"{metrics['Accuracy']:.1%}")
    m2.metric("PRECISION", f"{metrics['Precision']:.1%}")
    m3.metric("RECALL", f"{metrics['Recall']:.1%}")
    m4.metric("F1 SCORE", f"{metrics['F1 Score']:.1%}")

    left, right = st.columns(2)

    with left:
        labels = ["Low", "Medium", "High"]
        fig_cm = px.imshow(
            cm, x=labels, y=labels,
            color_continuous_scale=["#FFFFFF", "#FF5D8F"],
            labels=dict(x="Predicted", y="Actual", color="Count"),
            text_auto=True,
        )
        fig_cm.update_traces(textfont=dict(family="Outfit", size=15, color="#1F2333"))
        plotly_theme(fig_cm, "Congestion Confusion Matrix")
        st.plotly_chart(fig_cm, use_container_width=True)

    with right:
        imp_df = importances.sort_values().reset_index()
        imp_df.columns = ["Feature", "Importance"]
        fig_imp = px.bar(
            imp_df, x="Importance", y="Feature", orientation="h",
            color="Importance", color_continuous_scale=["#3A86FF", "#8B5CF6", "#FF5D8F"],
        )
        fig_imp.update_layout(coloraxis_showscale=False, yaxis_title="", xaxis_title="Importance")
        plotly_theme(fig_imp, "Feature Importance")
        st.plotly_chart(fig_imp, use_container_width=True)

with tab3:
    st.subheader("🚦 Live congestion scanner")

    defaults = {
        "VehicleCount": float(df["VehicleCount"].median()),
        "AverageSpeed": float(df["AverageSpeed"].median()),
        "RoadOccupancy": float(df["RoadOccupancy"].median()),
        "Temperature": float(df["Temperature"].median()),
        "Rainfall": float(df["Rainfall"].median()),
        "Hour": 18.0,
        "DayOfWeek": 0.0,
        "IsWeekend": 0.0,
        "PreviousVehicleCount": float(df["PreviousVehicleCount"].median()),
    }

    cols = st.columns(3)
    inputs = {}

    for i, feature in enumerate(FEATURES):
        with cols[i % 3]:
            inputs[feature] = st.number_input(
                feature,
                value=defaults[feature],
                format="%.2f",
            )

    if st.button("⚡ RUN CONGESTION PREDICTION", type="primary", use_container_width=True):
        sample = pd.DataFrame([inputs])
        prediction = model.predict(sample)[0]
        probabilities = model.predict_proba(sample)[0]
        class_probs = dict(zip(model.classes_, probabilities))

        r1, r2, r3 = st.columns(3)
        r1.metric("PREDICTED LEVEL", prediction)
        r2.metric("HIGH-RISK PROBABILITY", f"{class_probs.get('High', 0):.1%}")
        r3.metric("MEDIUM-RISK PROBABILITY", f"{class_probs.get('Medium', 0):.1%}")

        prob_df = pd.DataFrame(
            {"Level": list(class_probs.keys()), "Probability": list(class_probs.values())}
        )
        fig_donut = px.pie(
            prob_df, names="Level", values="Probability", hole=0.55,
            color="Level", color_discrete_map=LEVEL_COLORS,
        )
        fig_donut.update_traces(textfont=dict(family="Outfit", size=14), textinfo="percent+label")
        plotly_theme(fig_donut, "Predicted Congestion Probability")
        st.plotly_chart(fig_donut, use_container_width=True)

        if prediction == "High":
            st.error("⚠️ HIGH CONGESTION — traffic intervention recommended.")
        elif prediction == "Medium":
            st.warning("🟠 MEDIUM CONGESTION — monitor traffic conditions.")
        else:
            st.success("🟢 LOW CONGESTION — traffic flow currently looks healthy.")

st.divider()
st.caption(
    "SMART CITY TRAFFIC INTELLIGENCE · Synthetic demo thresholds are illustrative "
    "and should not be treated as road-safety limits."
)
# python -m streamlit run app.py
# Requires plotly: pip install plotly