"""FRONTEND - Streamlit dashboard
Backend API-ku requests anuppi, charts-a kaatum.
Run: streamlit run app.py   (munnaadi backend run aagi irukkanum)
"""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API = "http://127.0.0.1:8000"

st.set_page_config(page_title="Website Traffic Analytics", page_icon="📊", layout="wide")


@st.cache_data(ttl=60)
def get(path: str, **params):
    r = requests.get(f"{API}{path}", params=params, timeout=60)
    r.raise_for_status()
    return r.json()


# ---------- Backend connect aagudha-nu check ----------
try:
    opts = get("/filters")
except Exception:
    st.error("Backend connect aagala. Mudhalla `uvicorn backend:app --reload` run pannunga.")
    st.stop()

# ---------- Sidebar filters ----------
st.sidebar.title("Filters")
source = st.sidebar.selectbox("Traffic Source", ["All"] + opts["sources"])
device = st.sidebar.selectbox("Device", ["All"] + opts["devices"])
st.sidebar.caption("Bots automatic-a remove aagidum.")

st.title("📊 Website Traffic Analytics Dashboard")

# ---------- KPI cards ----------
s = get("/summary", source=source, device=device)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Sessions", f"{s['total_sessions']:,}")
c2.metric("Conversions", f"{s['conversions']:,}")
c3.metric("Conversion Rate", f"{s['conversion_rate']}%")
c4.metric("Revenue", f"₹{s['total_revenue']:,.0f}")
c5.metric("Avg Pages/Visit", s["avg_pages"])

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📈 Traffic", "🎯 Sources & Funnel", "👥 Segments", "🔮 Forecast & ML", "🤖 Bots"])

# ---------- Tab 1: Traffic ----------
with tab1:
    d = pd.DataFrame(get("/daily-traffic", source=source, device=device))
    fig = px.line(d, x="date", y="sessions", title="Daily Sessions")
    st.plotly_chart(fig, width="stretch")
    fig2 = px.bar(d, x="date", y="revenue", title="Daily Revenue")
    st.plotly_chart(fig2, width="stretch")

# ---------- Tab 2: Sources & Funnel ----------
with tab2:
    left, right = st.columns(2)
    src = pd.DataFrame(get("/sources"))
    with left:
        st.plotly_chart(px.bar(src, x="source", y="revenue", color="source",
                               title="Revenue by Source"), width="stretch")
        st.dataframe(src, width="stretch", hide_index=True)
    with right:
        f = pd.DataFrame(get("/funnel", source=source, device=device))
        st.plotly_chart(go.Figure(go.Funnel(y=f["stage"], x=f["users"],
                                            textinfo="value+percent initial")),
                        width="stretch")
        st.dataframe(f, width="stretch", hide_index=True)
    best = src.sort_values("conversion_rate", ascending=False).iloc[0]
    st.info(f"💡 Insight: **{best['source']}** source-ku conversion rate romba "
            f"jaasthi ({best['conversion_rate']}%). Inga marketing budget increase pannalaam.")

# ---------- Tab 3: Segments ----------
with tab3:
    k = st.slider("Segments count (K)", 2, 5, 3)
    seg = pd.DataFrame(get("/segments", k=k))
    st.dataframe(seg, width="stretch", hide_index=True)
    st.plotly_chart(px.pie(seg, names="segment", values="visitors",
                           title="Visitor Segments"), width="stretch")
    st.plotly_chart(px.bar(seg, x="segment", y="conversion_rate",
                           title="Conversion Rate by Segment (%)"), width="stretch")

# ---------- Tab 4: Forecast & ML ----------
with tab4:
    days = st.slider("Forecast days", 7, 30, 14)
    fc = get("/forecast", days=days)
    h, p = pd.DataFrame(fc["history"]), pd.DataFrame(fc["forecast"])
    fig = go.Figure()
    fig.add_scatter(x=h["date"], y=h["sessions"], name="Actual")
    fig.add_scatter(x=p["date"], y=p["predicted"], name="Forecast", line=dict(dash="dash"))
    fig.add_scatter(x=p["date"], y=p["upper"], line=dict(width=0), showlegend=False)
    fig.add_scatter(x=p["date"], y=p["lower"], fill="tonexty", line=dict(width=0),
                    name="95% range", fillcolor="rgba(0,120,255,0.15)")
    fig.update_layout(title="Traffic Forecast")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Conversion Prediction Model (Random Forest)")
    m = get("/conversion-model")
    a, b = st.columns(2)
    a.metric("Accuracy", f"{m['accuracy']}%")
    b.metric("ROC-AUC", m["roc_auc"])
    fi = pd.DataFrame(m["feature_importance"])
    st.plotly_chart(px.bar(fi, x="importance", y="feature", orientation="h",
                           title="Vaangurathuku edhu mukkiyam?"), width="stretch")

# ---------- Tab 5: Bots ----------
with tab5:
    b = get("/bots")
    x, y, z = st.columns(3)
    x.metric("Total Sessions", f"{b['total_sessions']:,}")
    y.metric("Bot Sessions", f"{b['bot_sessions']:,}")
    z.metric("Bot %", f"{b['bot_percent']}%")
    cmp = pd.DataFrame({
        "Type": ["Human", "Bot"],
        "Avg Pages": [b["human_avg_pages"], b["bot_avg_pages"]],
        "Avg Duration (s)": [b["human_avg_duration"], b["bot_avg_duration"]]})
    st.dataframe(cmp, width="stretch", hide_index=True)
    st.caption("Bots: neraya pages, but konjam seconds-la vittu poiduvaanga.")
