# services/frontend/app.py
import os
import sys
import time

# Dynamic Path Injection: Find the root folder ('autonomous_analyst') and add it to Python's search path
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import streamlit as st
import pandas as pd
import plotly.express as px
from sqlalchemy import create_engine
import urllib.request

# --- NEW IMPORT: Bring in the table definitions ---
from services.backend.models import Base

# --- 1. System Configuration ---
st.set_page_config(
    page_title="Analyst Command Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Your exact local database connection string
POSTGRES_URI = os.getenv("POSTGRES_URI", "postgresql://postgres:Aarokek@localhost:5433/analyst_db")

@st.cache_resource
def init_database():
    """Initializes the database engine and ensures tables exist."""
    try:
        engine = create_engine(POSTGRES_URI)
        # FIX: Explicitly create the event_logs table if it's missing
        Base.metadata.create_all(bind=engine)
        return engine
    except Exception as e:
        st.error(f"Database initialization failed: {e}")
        return None

# Initialize the engine
engine = init_database()

def load_data():
    """Pulls the entire audit log from PostgreSQL into a Pandas DataFrame."""
    if engine is None:
        return pd.DataFrame()
    try:
        query = "SELECT * FROM event_logs ORDER BY timestamp DESC"
        df = pd.read_sql(query, engine)
        return df
    except Exception as e:
        st.error(f"Database read failed: {e}")
        return pd.DataFrame()

# --- 2. Dashboard Header ---
st.title("🛡️ Autonomous Analyst Command Center")
st.markdown("Near real-time telemetry and cognitive audit trails from the Multi-Modal Agent.")

df = load_data()

# Handle empty state gracefully if no rows have been written yet
if df.empty:
    st.info("📊 **Database Connected Successfully!** However, the `event_logs` table is currently empty.")
    st.markdown("""
    To populate this dashboard with live data:
    1. Open a separate terminal and run your agent pipeline: `python test_agent.py`
    2. The dashboard will automatically detect new data.
    """)
    
    # Run the polling loop even if empty so it catches the first event
    st.divider()
    st.caption("Live Polling Active: Waiting for data...")
    time.sleep(3)
    st.rerun()

# --- 3. Top-Level Metrics (Only runs if data exists) ---
total_events = len(df)
critical_events = len(df[df['risk_score'] > 75])
avg_confidence = df['confidence'].mean() * 100

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Detections", total_events)
col2.metric("Critical Alerts", critical_events, delta_color="inverse")
col3.metric("Avg AI Confidence", f"{avg_confidence:.1f}%")

try:
    urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=1)
    col4.metric("FastAPI Gateway", "ONLINE", "Stable")
except:
    col4.metric("FastAPI Gateway", "OFFLINE", "-Check Console", delta_color="inverse")

st.divider()

# --- 4. Main Layout: Charts & Live Audit ---
left_col, right_col = st.columns([2, 1])

with left_col:
    st.subheader("📈 Risk Timeline")
    fig = px.scatter(
        df, 
        x="timestamp", 
        y="risk_score", 
        color="label",
        size="confidence",
        hover_data=["id"],
        title="Event Risk Scores Over Time",
        color_discrete_sequence=px.colors.qualitative.Set1
    )
    fig.add_hline(y=75, line_dash="dash", line_color="red", annotation_text="Alert Threshold")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📋 Raw Audit Log")
    display_df = df[['timestamp', 'label', 'confidence', 'risk_score', 'alert_triggered']]
    st.dataframe(display_df, use_container_width=True)

with right_col:
    st.subheader("🚨 Latest Critical Event")
    critical_df = df[df['risk_score'] > 75]
    
    if not critical_df.empty:
        latest_critical = critical_df.iloc[0]
        st.error(f"**Alert:** {latest_critical['label'].upper()} detected!")
        st.caption(f"Time: {latest_critical['timestamp']} | Risk: {latest_critical['risk_score']}/100")
        
        crop_path = latest_critical['crop_path']
        if os.path.exists(crop_path):
            st.image(crop_path, caption=f"Evidence: {latest_critical['id']}", use_container_width=True)
        else:
            st.warning("Image file no longer exists in storage cache.")
            
        st.markdown("**Agent Reasoning:**")
        st.info(latest_critical['analysis_reasoning'])
    else:
        st.success("No critical events detected recently. Sector is secure.")

# --- 5. Auto-Refresh Polling Loop ---
st.divider()
st.caption("Live Polling Active: Refreshing every 3 seconds...")
time.sleep(3)
st.rerun()