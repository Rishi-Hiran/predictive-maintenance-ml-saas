import json
from datetime import date, timedelta
import os
import pandas as pd
import streamlit as st
import joblib

st.set_page_config(page_title="Predictive Maintenance Reminder", layout="wide")

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
MODEL_DIR = os.path.join(ROOT, "model")

MODEL_PATH = os.path.join(MODEL_DIR, "predictive_maintenance_model.joblib")
META_PATH = os.path.join(MODEL_DIR, "model_metadata.json")
DEMO_PATH = os.path.join(DATA_DIR, "appliances_demo.csv")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_meta():
    with open(META_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def risk_band(days_left: int) -> str:
    if days_left <= 0: return "Overdue"
    if days_left <= 14: return "High"
    if days_left <= 45: return "Medium"
    return "Low"

def next_service_date(days_left: int) -> date:
    return date.today() + timedelta(days=max(int(days_left), 0))

def predict_days_left(model, row: dict) -> int:
    df = pd.DataFrame([row]).copy()
    if "appliance_name" in df.columns:
        df = df.drop(columns=["appliance_name"])
    return int(round(model.predict(df)[0]))

st.title("🏠 Predictive Maintenance Reminder (India Context)")
st.caption("ML-based next service prediction. Includes India star rating + voltage/outage + water hardness. Dust level excluded.")

page = st.sidebar.radio("Navigate", ["Dashboard", "Predict One", "Bulk Predict (CSV)", "Model Info"])

model = load_model()
meta = load_meta()

if page == "Dashboard":
    st.subheader("Demo Household Dashboard")
    demo = pd.read_csv(DEMO_PATH)

    preds = [predict_days_left(model, r.to_dict()) for _, r in demo.iterrows()]
    demo["predicted_days_to_next_service"] = preds
    demo["risk"] = demo["predicted_days_to_next_service"].apply(risk_band)
    demo["next_service_date"] = demo["predicted_days_to_next_service"].apply(lambda d: next_service_date(d).isoformat())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total appliances", len(demo))
    c2.metric("Overdue", int((demo["predicted_days_to_next_service"] <= 0).sum()))
    c3.metric("High risk (≤14 days)", int((demo["predicted_days_to_next_service"].between(1,14)).sum()))
    c4.metric("Avg days left", int(round(demo["predicted_days_to_next_service"].mean())))

    st.dataframe(demo.sort_values("predicted_days_to_next_service"), use_container_width=True)

elif page == "Predict One":
    st.subheader("Predict for one appliance")
    col1, col2 = st.columns(2)

    with col1:
        appliance_name = st.text_input("Appliance name", "My Appliance")
        appliance_type = st.selectbox("Appliance type", ["AC","Refrigerator","Washing Machine","Water Purifier","Geyser","Microwave","Air Purifier","Ceiling Fan","RO Pump","Inverter"])
        brand_tier = st.selectbox("Brand tier", ["Budget","Mid","Premium"])
        usage_level = st.selectbox("Usage level", ["Low","Medium","High"])
        city_tier = st.selectbox("City tier", ["Tier 1","Tier 2","Tier 3"])
        star_rating = st.slider("Star rating (1–5)", 1, 5, 4)

        age_years = st.number_input("Age (years)", 0.2, 12.0, 3.0, 0.1)
        usage_hours_per_day = st.number_input("Usage hours/day", 0.2, 24.0, 6.0, 0.1)

    with col2:
        voltage_fluctuation_index = st.slider("Voltage fluctuation index (0–1)", 0.0, 1.0, 0.4, 0.01)
        power_outage_days_per_month = st.slider("Power outage days/month", 0.0, 18.0, 2.0, 0.5)
        water_hardness_ppm = st.slider("Water hardness (ppm)", 50, 600, 250, 10)
        ambient_temp_c = st.slider("Ambient temperature (°C)", 15, 45, 32, 1)
        humidity_level = st.slider("Humidity level (0–1)", 0.25, 0.95, 0.62, 0.01)
        maintenance_quality = st.slider("Maintenance quality (0–1)", 0.2, 0.95, 0.70, 0.01)
        past_breakdowns = st.slider("Past breakdowns", 0, 6, 1, 1)
        under_warranty = st.selectbox("Under warranty?", [0,1], format_func=lambda x: "Yes" if x==1 else "No")
        last_service_days_ago = st.slider("Days since last service", 0, 420, 150, 5)

    row = dict(
        appliance_name=appliance_name,
        appliance_type=appliance_type,
        brand_tier=brand_tier,
        usage_level=usage_level,
        city_tier=city_tier,
        star_rating=star_rating,
        age_years=age_years,
        usage_hours_per_day=usage_hours_per_day,
        voltage_fluctuation_index=voltage_fluctuation_index,
        power_outage_days_per_month=power_outage_days_per_month,
        water_hardness_ppm=water_hardness_ppm,
        ambient_temp_c=ambient_temp_c,
        humidity_level=humidity_level,
        maintenance_quality=maintenance_quality,
        past_breakdowns=past_breakdowns,
        under_warranty=under_warranty,
        last_service_days_ago=last_service_days_ago
    )

    if st.button("Predict"):
        days_left = predict_days_left(model, row)
        st.metric("Predicted days to next service", days_left)
        st.metric("Risk", risk_band(days_left))
        st.metric("Next service date", next_service_date(days_left).strftime("%d %b %Y"))

elif page == "Bulk Predict (CSV)":
    st.subheader("Bulk Predict from CSV")
    st.write("Upload a CSV with the same columns as `data/appliances_demo.csv`.")

    up = st.file_uploader("Upload CSV", type=["csv"])
    if up is not None:
        df = pd.read_csv(up)
        preds = [predict_days_left(model, r.to_dict()) for _, r in df.iterrows()]
        df["predicted_days_to_next_service"] = preds
        df["risk"] = df["predicted_days_to_next_service"].apply(risk_band)
        df["next_service_date"] = df["predicted_days_to_next_service"].apply(lambda d: next_service_date(d).isoformat())
        st.dataframe(df, use_container_width=True)
        st.download_button("Download predictions CSV", df.to_csv(index=False).encode("utf-8"), "predictions.csv", "text/csv")

elif page == "Model Info":
    st.subheader("Model metadata")
    st.json(meta)
