"""BACKEND - FastAPI
Database-la irundhu data eduthu analysis + ML pannum, JSON-a frontend-ku tharum.
Run: uvicorn backend:app --reload
Docs: http://127.0.0.1:8000/docs
"""
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, Query
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from database import load_sessions

app = FastAPI(title="Website Traffic Analytics API")


def _data(source: Optional[str] = None, device: Optional[str] = None,
          include_bots: bool = False) -> pd.DataFrame:
    df = load_sessions(include_bots=include_bots)
    if source and source != "All":
        df = df[df["source"] == source]
    if device and device != "All":
        df = df[df["device"] == device]
    return df


@app.get("/")
def home():
    return {"message": "Website Traffic Analytics API is running"}


@app.get("/filters")
def filters():
    df = load_sessions(include_bots=True)
    return {"sources": sorted(df["source"].unique().tolist()),
            "devices": sorted(df["device"].unique().tolist())}


@app.get("/summary")
def summary(source: str = "All", device: str = "All"):
    df = _data(source, device)
    if df.empty:
        return {}
    return {
        "total_sessions": int(len(df)),
        "conversions": int(df["converted"].sum()),
        "conversion_rate": round(float(df["converted"].mean()) * 100, 2),
        "total_revenue": round(float(df["revenue"].sum()), 2),
        "avg_pages": round(float(df["pages_viewed"].mean()), 2),
        "avg_duration_sec": round(float(df["duration_sec"].mean()), 1),
    }


@app.get("/daily-traffic")
def daily_traffic(source: str = "All", device: str = "All"):
    df = _data(source, device)
    d = df.groupby("date").agg(sessions=("session_id", "count"),
                               conversions=("converted", "sum"),
                               revenue=("revenue", "sum")).reset_index()
    d["date"] = d["date"].dt.strftime("%Y-%m-%d")
    return d.to_dict(orient="records")


@app.get("/sources")
def sources():
    """Each traffic source-oda performance."""
    df = _data()
    g = df.groupby("source").agg(sessions=("session_id", "count"),
                                 conversions=("converted", "sum"),
                                 revenue=("revenue", "sum")).reset_index()
    g["conversion_rate"] = (g["conversions"] / g["sessions"] * 100).round(2)
    g["revenue_per_session"] = (g["revenue"] / g["sessions"]).round(2)
    return g.sort_values("revenue", ascending=False).to_dict(orient="records")


@app.get("/funnel")
def funnel(source: str = "All", device: str = "All"):
    df = _data(source, device)
    steps = [("Visited", len(df)),
             ("Added to Cart", int(df["added_to_cart"].sum())),
             ("Reached Checkout", int(df["reached_checkout"].sum())),
             ("Purchased", int(df["converted"].sum()))]
    out, prev = [], None
    for name, val in steps:
        drop = 0.0 if prev in (None, 0) else round((1 - val / prev) * 100, 1)
        out.append({"stage": name, "users": val, "drop_from_previous_pct": drop})
        prev = val
    return out


@app.get("/bots")
def bots():
    df = load_sessions(include_bots=True)
    n_bot = int(df["is_bot"].sum())
    return {
        "total_sessions": int(len(df)),
        "bot_sessions": n_bot,
        "bot_percent": round(n_bot / len(df) * 100, 2),
        "bot_avg_pages": round(float(df[df.is_bot == 1]["pages_viewed"].mean()), 1),
        "human_avg_pages": round(float(df[df.is_bot == 0]["pages_viewed"].mean()), 1),
        "bot_avg_duration": round(float(df[df.is_bot == 1]["duration_sec"].mean()), 1),
        "human_avg_duration": round(float(df[df.is_bot == 0]["duration_sec"].mean()), 1),
    }


@app.get("/segments")
def segments(k: int = Query(3, ge=2, le=5)):
    """K-Means clustering: visitors-a groups-a pirikkum."""
    df = _data()
    feats = df[["pages_viewed", "duration_sec", "added_to_cart"]]
    X = StandardScaler().fit_transform(feats)
    df = df.assign(cluster=KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X))
    prof = df.groupby("cluster").agg(
        visitors=("session_id", "count"),
        avg_pages=("pages_viewed", "mean"),
        avg_duration=("duration_sec", "mean"),
        cart_rate=("added_to_cart", "mean"),
        conversion_rate=("converted", "mean"),
        revenue=("revenue", "sum")).reset_index()
    # conversion rate-a vechu names kudukkurom (low -> high)
    prof = prof.sort_values("conversion_rate").reset_index(drop=True)
    names = (["Low-Intent Visitors", "Engaged Browsers", "High-Intent Buyers"] if k == 3
             else [f"Segment {i + 1}" for i in range(k)])
    prof["segment"] = names
    for c in ["avg_pages", "avg_duration"]:
        prof[c] = prof[c].round(1)
    prof["cart_rate"] = (prof["cart_rate"] * 100).round(1)
    prof["conversion_rate"] = (prof["conversion_rate"] * 100).round(2)
    prof["revenue"] = prof["revenue"].round(0)
    return prof.drop(columns="cluster").to_dict(orient="records")


@app.get("/forecast")
def forecast(days: int = Query(14, ge=1, le=60)):
    """Next N days traffic forecast (trend + day-of-week, Ridge regression)."""
    d = _data().groupby("date").size().rename("sessions").reset_index()
    d["t"] = np.arange(len(d))
    d["dow"] = d["date"].dt.dayofweek

    def make_X(t, dow):
        return np.column_stack([t, np.eye(7)[dow]])

    X, y = make_X(d["t"].values, d["dow"].values), d["sessions"].values
    model = Ridge(alpha=1.0).fit(X, y)
    resid_std = float(np.std(y - model.predict(X)))

    last = d["date"].max()
    fdates = pd.date_range(last + pd.Timedelta(days=1), periods=days)
    ft = np.arange(len(d), len(d) + days)
    pred = model.predict(make_X(ft, fdates.dayofweek.values))
    hist = d.tail(30)
    return {
        "history": [{"date": r.date.strftime("%Y-%m-%d"), "sessions": int(r.sessions)}
                    for r in hist.itertuples()],
        "forecast": [{"date": dt.strftime("%Y-%m-%d"),
                      "predicted": round(float(p)),
                      "lower": round(float(p - 1.96 * resid_std)),
                      "upper": round(float(p + 1.96 * resid_std))}
                     for dt, p in zip(fdates, pred)],
    }


@app.get("/conversion-model")
def conversion_model():
    """Random Forest: yaaru vaangvaanga-nu predict pannum + eduthu muhiyamaana factors."""
    df = _data()
    X = pd.get_dummies(df[["source", "device", "pages_viewed", "duration_sec",
                           "added_to_cart"]], columns=["source", "device"])
    y = df["converted"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                          random_state=42, stratify=y)
    rf = RandomForestClassifier(n_estimators=150, random_state=42,
                                class_weight="balanced", n_jobs=-1).fit(Xtr, ytr)
    proba = rf.predict_proba(Xte)[:, 1]
    imp = (pd.Series(rf.feature_importances_, index=X.columns)
           .sort_values(ascending=False).head(8))
    return {
        "accuracy": round(accuracy_score(yte, rf.predict(Xte)) * 100, 2),
        "roc_auc": round(float(roc_auc_score(yte, proba)), 3),
        "feature_importance": [{"feature": k, "importance": round(float(v), 4)}
                               for k, v in imp.items()],
    }
