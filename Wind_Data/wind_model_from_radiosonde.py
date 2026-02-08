import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score
import joblib

# ============================================================
# NN TRAINING FUNCTION
# ============================================================

def train_wind_models_from_df_nn(df, make_plots=True):
    """
    Trains altitude-based wind speed and direction models
    using neural networks.
    """

    # --------------------------------------------------------
    # Extract & clean data
    # --------------------------------------------------------
    alt = df[' GPS altitude [km]'].values * 1000.0
    wind_speed = df[' GPS wind speed [m/s]'].values
    wind_dir_deg = df[' GPS wind direction [deg]'].values

    mask = (
        np.isfinite(alt) &
        np.isfinite(wind_speed) &
        np.isfinite(wind_dir_deg)
    )

    alt = alt[mask]
    wind_speed = wind_speed[mask]
    wind_dir_deg = wind_dir_deg[mask]

    X = alt.reshape(-1, 1)

    # --------------------------------------------------------
    # Direction → sin / cos
    # --------------------------------------------------------
    wind_dir_rad = np.deg2rad(wind_dir_deg)
    wind_sin = np.sin(wind_dir_rad)
    wind_cos = np.cos(wind_dir_rad)

    # --------------------------------------------------------
    # Neural networks (small, smooth, stable)
    # --------------------------------------------------------
    def make_nn():
        return Pipeline([
            ("scaler", StandardScaler()),
            ("nn", MLPRegressor(
                hidden_layer_sizes=(64, 64),
                activation="tanh",
                solver="adam",
                max_iter=5000,
                random_state=1
            ))
        ])

    speed_model = make_nn()
    sin_model   = make_nn()
    cos_model   = make_nn()

    speed_model.fit(X, wind_speed)
    sin_model.fit(X, wind_sin)
    cos_model.fit(X, wind_cos)

    # --------------------------------------------------------
    # Predictions (training set)
    # --------------------------------------------------------
    V_pred = speed_model.predict(X)
    s_pred = sin_model.predict(X)
    c_pred = cos_model.predict(X)

    mag = np.sqrt(s_pred**2 + c_pred**2)
    mag[mag < 1e-6] = 1.0
    s_pred /= mag
    c_pred /= mag

    dir_pred = (np.rad2deg(np.arctan2(s_pred, c_pred)) % 360.0)

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------
    r2_speed = r2_score(wind_speed, V_pred)
    r2_sin   = r2_score(wind_sin, s_pred)
    r2_cos   = r2_score(wind_cos, c_pred)

    dir_error = np.angle(
        np.exp(1j * (np.deg2rad(dir_pred - wind_dir_deg)))
    )
    dir_rmse = np.sqrt(np.mean(np.rad2deg(dir_error)**2))

    print("=" * 60)
    print("NN RADIOSONDE WIND MODEL FIT METRICS")
    print("=" * 60)
    print(f"Wind speed R²           : {r2_speed:.4f}")
    print(f"Wind direction sin R²   : {r2_sin:.4f}")
    print(f"Wind direction cos R²   : {r2_cos:.4f}")
    print(f"Wind direction RMSE     : {dir_rmse:.2f} deg")
    print("=" * 60)

    # --------------------------------------------------------
    # Plots
    # --------------------------------------------------------
    if make_plots:
        h_plot = np.linspace(0, alt.max(), 400).reshape(-1, 1)
        V_plot = speed_model.predict(h_plot)

        s_plot = sin_model.predict(h_plot)
        c_plot = cos_model.predict(h_plot)
        mag = np.sqrt(s_plot**2 + c_plot**2)
        mag[mag < 1e-6] = 1.0
        s_plot /= mag
        c_plot /= mag
        dir_plot = (np.rad2deg(np.arctan2(s_plot, c_plot)) % 360.0)

        plt.figure(figsize=(12, 5))

        # Speed
        plt.subplot(1, 2, 1)
        plt.scatter(wind_speed, alt / 1000.0, s=8, alpha=0.4, label="Measured")
        plt.plot(V_plot, h_plot / 1000.0, "k", linewidth=2, label="NN model")
        plt.xlabel("Wind speed [m/s]")
        plt.ylabel("Altitude [km]")
        plt.title("NN Wind Speed vs Altitude")
        plt.grid(True)
        plt.legend()

        # Direction
        plt.subplot(1, 2, 2)
        plt.scatter(wind_dir_deg, alt / 1000.0, s=8, alpha=0.4, label="Measured")
        plt.plot(dir_plot, h_plot / 1000.0, "k", linewidth=2, label="NN model")
        plt.xlabel("Wind direction [deg]")
        plt.ylabel("Altitude [km]")
        plt.title("NN Wind Direction vs Altitude")
        plt.grid(True)
        plt.legend()

        plt.tight_layout()
        plt.show()

    # --------------------------------------------------------
    # Environment-compatible wind model
    # --------------------------------------------------------
    def wind_model(h_m):
        h = np.atleast_1d(h_m).reshape(-1, 1)

        V = speed_model.predict(h)
        s = sin_model.predict(h)
        c = cos_model.predict(h)

        mag = np.sqrt(s**2 + c**2)
        mag[mag < 1e-6] = 1.0
        s /= mag
        c /= mag

        theta = np.arctan2(s, c)

        return np.array([
            (V * np.cos(theta)).item(),
            (V * np.sin(theta)).item(),
            0.0
        ])

    return wind_model, speed_model, sin_model, cos_model



# ============================================================
# SAVE / LOAD (unchanged)
# ============================================================

def save_models(path, speed_model, sin_model, cos_model):
    joblib.dump({
        "speed": speed_model,
        "sin": sin_model,
        "cos": cos_model
    }, path)


def load_wind_model(path):
    models = joblib.load(path)
    speed_model = models["speed"]
    sin_model = models["sin"]
    cos_model = models["cos"]

    def wind_model(h_m):
        h = np.atleast_1d(h_m).reshape(-1, 1)
        V = speed_model.predict(h)
        s = sin_model.predict(h)
        c = cos_model.predict(h)

        mag = np.sqrt(s**2 + c**2)
        mag[mag < 1e-6] = 1.0
        s /= mag
        c /= mag

        theta = np.arctan2(s, c)

        return np.array([
            (V * np.cos(theta)).item(),
            (V * np.sin(theta)).item(),
            0.0
        ])

    return wind_model
