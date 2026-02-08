from wind_model_from_radiosonde import train_wind_models_from_df_nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 1. LOAD DATA
# ============================================================

csv_file = "DATA_2.csv"
df = pd.read_csv(csv_file)

# ============================================================
# 2. PARSE TIME
# ============================================================

date = df['date [y-m-d GMT]']
time = df[' time [h:m:s GMT]']

timestamp = pd.to_datetime(
    (date + " " + time).str.replace(r"\s+", " ", regex=True),
    format="%d-%m-%Y %H:%M:%S",
    utc=True
)

df["timestamp"] = timestamp
t0 = timestamp.iloc[0]
df["t_sec"] = (timestamp - t0).dt.total_seconds()

# ============================================================
# 3. NUMERIC CLEANING (unchanged)
# ============================================================

numeric_cols = [
    ' iMet pressure [mb]',
    ' iMet air temperature (corrected) [deg C]',
    ' iMet humidity [RH %]',
    ' iMet ascent rate [m/s]',
    ' GPS latitude',
    ' GPS longitude',
    ' GPS altitude [km]',
    ' GPS num satellites',
    ' GPS pressure [mb]',
    ' GPS wind speed [m/s]',
    ' GPS wind direction [deg]',
    ' GPS ascent rate [m/s]'
]

df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
df = df.replace(99999, np.nan)

df.loc[df[' GPS altitude [km]'] < 0, ' GPS altitude [km]'] = np.nan
df.loc[df[' GPS altitude [km]'] > 50, ' GPS altitude [km]'] = np.nan
df.loc[df[' GPS wind speed [m/s]'] > 150, ' GPS wind speed [m/s]'] = np.nan

df = df.dropna(subset=[' GPS altitude [km]'], how="all")

df[numeric_cols] = df[numeric_cols].interpolate(
    method="linear", limit=5, limit_direction="both"
)

df[' GPS wind speed [m/s]'] = (
    df[' GPS wind speed [m/s]']
    .rolling(7, center=True)
    .mean()
)

# ============================================================
# 4. TRAIN NN WIND MODEL (ONCE)
# ============================================================

wind_model_nn, speed_m, sin_m, cos_m = train_wind_models_from_df_nn(
    df,
    make_plots=True
)

# ============================================================
# 5. BUILD WIND LOOKUP TABLE (CRITICAL STEP)
# ============================================================

h_min = 0.0
h_max = 50000.0
dh = 50.0  # 50 m resolution (excellent)

h_grid = np.arange(h_min, h_max + dh, dh)

W = np.array([wind_model_nn(h) for h in h_grid])

Vx = W[:, 0]
Vy = W[:, 1]
Vz = W[:, 2]

# ============================================================
# 6. SAVE TABLE (FAST RUNTIME USE)
# ============================================================

np.savez(
    "radiosonde_wind_table_2.npz",
    altitude=h_grid,
    Vx=Vx,
    Vy=Vy,
    Vz=Vz
)

print("✅ Wind table saved: radiosonde_wind_table.npz")
print(f"   Altitude points: {len(h_grid)}")
print(f"   Resolution: {dh} m")
