"""DATA GENERATOR
Real dataset illana, idhu realistic dummy website data create panni DB-la podum.
Un own CSV irundha, adha DataFrame-a padichu database.insert_sessions() use pannalaam.
Run: python generate_data.py
"""
import numpy as np
import pandas as pd
from database import init_db, insert_sessions

rng = np.random.default_rng(42)
DAYS = 120
END = pd.Timestamp.today().normalize()
START = END - pd.Timedelta(days=DAYS - 1)

SOURCES = ["Google", "Instagram", "Direct", "Email", "Referral"]
SOURCE_P = [0.38, 0.25, 0.20, 0.09, 0.08]
SOURCE_BUY = {"Google": 0.07, "Instagram": 0.03, "Direct": 0.10, "Email": 0.14, "Referral": 0.05}
COUNTRIES = ["India", "USA", "UK", "UAE", "Singapore"]
COUNTRY_P = [0.6, 0.15, 0.1, 0.1, 0.05]

rows = []
sid = 1
for i, day in enumerate(pd.date_range(START, END)):
    # weekend dip + slow growth trend + random noise
    weekday_factor = 0.8 if day.dayofweek >= 5 else 1.0
    base = (300 + i * 1.5) * weekday_factor
    n = int(rng.normal(base, 25))
    for _ in range(n):
        is_bot = rng.random() < 0.06
        source = rng.choice(SOURCES, p=SOURCE_P)
        device = rng.choice(["Mobile", "Desktop", "Tablet"], p=[0.62, 0.33, 0.05])
        country = rng.choice(COUNTRIES, p=COUNTRY_P)

        if is_bot:
            pages = int(rng.integers(20, 80))
            duration = float(rng.uniform(1, 8))
            cart = checkout = conv = 0
            revenue = 0.0
        else:
            pages = max(1, int(rng.poisson(4)))
            duration = float(max(5, rng.normal(40 * pages, 60)))
            p = SOURCE_BUY[source] * (1.2 if device == "Desktop" else 0.9)
            p *= min(2.0, 0.5 + pages / 6)         # more pages -> more intent
            buy = rng.random() < min(p, 0.6)
            cart = int(buy or rng.random() < 0.18)
            checkout = int(buy or (cart and rng.random() < 0.35))
            conv = int(buy)
            revenue = float(round(rng.gamma(4, 450), 2)) if conv else 0.0

        rows.append((sid, day.strftime("%Y-%m-%d"), source, device, country,
                     pages, round(duration, 1), cart, checkout, conv,
                     int(is_bot), revenue))
        sid += 1

df = pd.DataFrame(rows, columns=[
    "session_id", "date", "source", "device", "country", "pages_viewed",
    "duration_sec", "added_to_cart", "reached_checkout", "converted",
    "is_bot", "revenue"])

init_db()
insert_sessions(df)
print(f"Done! {len(df):,} sessions DB-la save aayiduchu ({DAYS} days).")
