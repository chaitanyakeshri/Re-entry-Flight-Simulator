import numpy as np
import matplotlib.pyplot as plt


class Environment:
    """
    Atmospheric and Environmental Model
    ===================================

    Implements a 1976 International Standard Atmosphere (ISA) model with
    extensions into the lower thermosphere, suitable for atmospheric
    entry and descent simulations.

    Coverage:
    ---------
    - ISA 1976: Sea level to 86 km
    - Extended exponential thermosphere: 86–125 km

    Provides:
    ----------
    - Density
    - Pressure
    - Temperature
    - Dynamic viscosity (Sutherland's law)
    - Gravity variation with altitude
    - Wind velocity interface (pluggable models)

    Intended Use:
    -------------
    - 6-DOF atmospheric entry simulations
    - Shallow and steep reentry trajectories
    - Guidance, navigation, and control (GNC) analysis
    """

    def __init__(self, wind_model=None):
        # ------------------------------------------------------------------
        # Physical constants (ISA 1976)
        # ------------------------------------------------------------------
        self.T0 = 288.15           # Sea-level temperature [K]
        self.p0 = 101325.0         # Sea-level pressure [Pa]
        self.g0 = 9.80665          # Standard gravity [m/s²]
        self.R  = 287.05287        # Specific gas constant for air [J/kg/K]

        # ------------------------------------------------------------------
        # Thermosphere extension parameters
        # ------------------------------------------------------------------
        self.h_thermo = 86000.0    # ISA upper boundary [m]
        self.T_thermo = 186.87     # Temperature at 86 km [K]
        self.H_thermo = 7000.0     # Nominal scale height [m]

        # ------------------------------------------------------------------
        # Extended ISA layer definition (up to 86 km)
        #
        # h_base : layer base altitude [m]
        # lapse  : temperature lapse rate [K/m]
        # ------------------------------------------------------------------
        self.h_base = np.array([
            0.0,
            11000.0,
            20000.0,
            32000.0,
            47000.0,
            51000.0,
            71000.0,
            86000.0
        ])

        self.lapse = np.array([
            -0.0065,   # 0–11 km   (Troposphere)
            0.0,       # 11–20 km  (Tropopause)
            0.0010,    # 20–32 km  (Stratosphere)
            0.0028,    # 32–47 km
            0.0,       # 47–51 km  (Stratopause)
            -0.0028,   # 51–71 km  (Mesosphere)
            -0.0020    # 71–86 km
        ])

        # Precompute temperature and pressure at each layer base
        self._compute_layer_bases()

        # Wind model interface (callable: altitude → velocity)
        self.wind_model = wind_model if wind_model else self._zero_wind

    # ------------------------------------------------------------------
    # ISA CORE IMPLEMENTATION
    # ------------------------------------------------------------------
    def _compute_layer_bases(self):
        """
        Precompute temperature and pressure at the base of each ISA layer.
        This avoids repeated integration during runtime queries.
        """
        self.T_base = np.zeros_like(self.h_base)
        self.p_base = np.zeros_like(self.h_base)

        self.T_base[0] = self.T0
        self.p_base[0] = self.p0

        for i in range(1, len(self.h_base)):
            h0 = self.h_base[i - 1]
            h1 = self.h_base[i]
            L  = self.lapse[i - 1]

            T0 = self.T_base[i - 1]
            p0 = self.p_base[i - 1]

            if abs(L) < 1e-12:
                # Isothermal layer
                self.T_base[i] = T0
                self.p_base[i] = p0 * np.exp(
                    -self.g0 * (h1 - h0) / (self.R * T0)
                )
            else:
                # Gradient layer
                self.T_base[i] = T0 + L * (h1 - h0)
                self.p_base[i] = p0 * (self.T_base[i] / T0) ** (
                    -self.g0 / (self.R * L)
                )

    def _layer_index(self, h):
        """
        Return ISA layer index corresponding to altitude h.
        """
        i = np.searchsorted(self.h_base, h, side="right") - 1
        return np.clip(i, 0, len(self.lapse) - 1)

    # ------------------------------------------------------------------
    # PUBLIC ATMOSPHERIC API
    # ------------------------------------------------------------------
    def get_density(self, altitude_m):
        """
        Air density ρ [kg/m³].

        Valid Range:
        ------------
        0–125 km

        Method:
        -------
        - ISA 1976 formulation up to 86 km
        - Exponential decay with adjusted scale height above 86 km
        """
        h = float(np.clip(altitude_m, 0.0, 125000.0))

        if h <= self.h_thermo:
            i = self._layer_index(h)
            L, hb, Tb, pb = (
                self.lapse[i],
                self.h_base[i],
                self.T_base[i],
                self.p_base[i],
            )

            if abs(L) < 1e-12:
                T = Tb
                p = pb * np.exp(
                    -self.get_gravity(h) * (h - hb) / (self.R * T)
                )
            else:
                T = Tb + L * (h - hb)
                p = pb * (T / Tb) ** (
                    -self.get_gravity(h) / (self.R * L)
                )

            return p / (self.R * T)

        else:
            # Adjusted thermosphere model (86–125 km)
            # Scale height increases significantly in this region
            H_eff = 12000.0
            rho_86 = self.get_density(self.h_thermo)
            return rho_86 * np.exp(-(h - self.h_thermo) / H_eff)

    def get_gravity(self, altitude_m):
        """
        Gravity acceleration [m/s²] using inverse-square law.

        Important for shallow-entry trajectories where gravity variation
        significantly affects flight path evolution.
        """
        Re = 6371000.0  # Earth mean radius [m]
        return self.g0 * (Re / (Re + altitude_m)) ** 2

    def get_pressure(self, altitude_m):
        """
        Static pressure [Pa], valid 0–120 km.
        """
        h = float(np.clip(altitude_m, 0.0, 120000.0))

        if h <= self.h_thermo:
            i = self._layer_index(h)
            L  = self.lapse[i]
            hb = self.h_base[i]
            Tb = self.T_base[i]
            pb = self.p_base[i]

            if abs(L) < 1e-12:
                return pb * np.exp(-self.g0 * (h - hb) / (self.R * Tb))
            else:
                T = Tb + L * (h - hb)
                return pb * (T / Tb) ** (-self.g0 / (self.R * L))

        else:
            p_86 = self.get_pressure(self.h_thermo)
            return p_86 * np.exp(-(h - self.h_thermo) / self.H_thermo)

    def get_temperature(self, altitude_m):
        """
        Static temperature [K], valid 0–120 km.
        """
        h = float(np.clip(altitude_m, 0.0, 120000.0))

        if h <= self.h_thermo:
            i = self._layer_index(h)
            return self.T_base[i] + self.lapse[i] * (h - self.h_base[i])
        else:
            # Upper atmosphere: weak positive gradient
            return self.T_thermo + 0.002 * (h - self.h_thermo)

    def get_viscosity(self, T):
        """
        Dynamic viscosity μ using Sutherland's law.

        Parameters
        ----------
        T : float
            Temperature [K]

        Returns
        -------
        float
            Dynamic viscosity [Pa·s]
        """
        mu0 = 1.716e-5  # Reference viscosity [kg/(m·s)]
        T0  = 273.15    # Reference temperature [K]
        S   = 110.4     # Sutherland constant [K]

        return mu0 * (T / T0) ** 1.5 * (T0 + S) / (T + S)

    # ------------------------------------------------------------------
    # WIND MODEL INTERFACE (REQUIRED BY SOLVER)
    # ------------------------------------------------------------------
    @staticmethod
    def _zero_wind(altitude_m):
        """
        Default wind model: zero wind everywhere.

        Returns inertial-frame wind velocity [m/s].
        """
        return np.zeros(3)

    def get_wind_velocity(self, altitude_m):
        """
        Wind velocity in INERTIAL frame.

        Parameters
        ----------
        altitude_m : float
            Altitude above sea level [m]

        Returns
        -------
        ndarray (3,)
            Inertial-frame wind velocity [Vx, Vy, Vz] [m/s]
        """
        return np.asarray(self.wind_model(altitude_m), dtype=float)


# ======================================================================
# STANDARD WIND MODELS
# ======================================================================
class WindModels:
    """
    Collection of standard analytic wind models.

    All models return inertial-frame wind velocity:
    [Vx, Vy, Vz] in m/s.
    """

    @staticmethod
    def constant_wind(Vx=0.0, Vy=0.0, Vz=0.0):
        """Uniform constant wind field."""
        def model(h):
            return np.array([Vx, Vy, Vz], dtype=float)
        return model

    @staticmethod
    def power_law_surface_wind(
        V_ref=10.0,
        h_ref=10.0,
        alpha=0.14,
        direction_deg=0.0
    ):
        """
        Power-law surface wind profile.

        V(h) = V_ref * (h / h_ref)^alpha
        """
        theta = np.deg2rad(direction_deg)

        def model(h):
            h_eff = max(h, 1.0)
            V = V_ref * (h_eff / h_ref) ** alpha
            return np.array([
                V * np.cos(theta),
                V * np.sin(theta),
                0.0
            ])

        return model

    @staticmethod
    def exponential_decay_wind(
        V0=15.0,
        h_scale=8000.0,
        direction_deg=0.0
    ):
        """
        Exponentially decaying wind profile.

        V(h) = V0 * exp(-h / h_scale)
        """
        theta = np.deg2rad(direction_deg)

        def model(h):
            V = V0 * np.exp(-h / h_scale)
            return np.array([
                V * np.cos(theta),
                V * np.sin(theta),
                0.0
            ])

        return model

    @staticmethod
    def layered_wind(layers):
        """
        Piecewise-constant layered wind model.

        layers = [
            (h_min, h_max, Vx, Vy),
            ...
        ]
        """
        def model(h):
            for h0, h1, Vx, Vy in layers:
                if h0 <= h < h1:
                    return np.array([Vx, Vy, 0.0])
            return np.zeros(3)

        return model

    @staticmethod
    def plot_wind_model(wind_model, n_samples=300):
        """
        Utility function to visualize a wind profile.
        """
        h = np.linspace(wind_model.h[0], wind_model.h[-1], n_samples)
        V = np.array([wind_model(hi) for hi in h])

        Vx, Vy, Vz = V[:, 0], V[:, 1], V[:, 2]
        Vmag = np.sqrt(Vx**2 + Vy**2 + Vz**2)

        fig, ax = plt.subplots(1, 2, figsize=(14, 5))

        ax[0].plot(Vx, h, label="Vx")
        ax[0].plot(Vy, h, label="Vy")
        ax[0].plot(Vz, h, label="Vz")
        ax[0].set_xlabel("Wind Velocity [m/s]")
        ax[0].set_ylabel("Altitude [m]")
        ax[0].set_title("Wind Components vs Altitude")
        ax[0].legend()
        ax[0].grid(True)

        ax[1].plot(Vmag, h, color="black")
        ax[1].set_xlabel("|V| [m/s]")
        ax[1].set_ylabel("Altitude [m]")
        ax[1].set_title("Wind Speed vs Altitude")
        ax[1].grid(True)

        ax[0].invert_yaxis()
        ax[1].invert_yaxis()

        plt.tight_layout()
        plt.show()


# ======================================================================
# TABULATED WIND MODEL
# ======================================================================
class TableWindModel:
    """
    Wind model based on tabulated altitude-dependent data.
    """

    def __init__(self, table_path):
        data = np.load(table_path)
        self.h  = data["altitude"]
        self.Vx = data["Vx"]
        self.Vy = data["Vy"]
        self.Vz = data["Vz"]

    def __call__(self, h):
        """
        Interpolate wind velocity at altitude h.
        """
        h = np.clip(h, self.h[0], self.h[-1])
        return np.array([
            np.interp(h, self.h, self.Vx),
            np.interp(h, self.h, self.Vy),
            np.interp(h, self.h, self.Vz),
        ])

    def __repr__(self):
        """
        Human-readable summary of the wind table.
        """
        return (
            "TableWindModel(\n"
            f"  Altitude range : {self.h[0]:.1f} → {self.h[-1]:.1f} m\n"
            f"  Entries        : {len(self.h)}\n"
            f"  Vx range       : [{self.Vx.min():.2f}, {self.Vx.max():.2f}] m/s\n"
            f"  Vy range       : [{self.Vy.min():.2f}, {self.Vy.max():.2f}] m/s\n"
            f"  Vz range       : [{self.Vz.min():.2f}, {self.Vz.max():.2f}] m/s\n"
            ")"
        )

    def print_wind_table(wind_model, every=1):
        """
        Print wind table entries to console.
        """
        print(f"{'Alt [m]':>10} | {'Vx [m/s]':>10} | {'Vy [m/s]':>10} | {'Vz [m/s]':>10}")
        print("-" * 50)

        for i in range(0, len(wind_model.h), every):
            print(
                f"{wind_model.h[i]:10.1f} | "
                f"{wind_model.Vx[i]:10.3f} | "
                f"{wind_model.Vy[i]:10.3f} | "
                f"{wind_model.Vz[i]:10.3f}"
            )






import matplotlib.pyplot as plt
def plot_full_environment(env, wind_model, max_alt_km=120):
    # 1. Generate Altitude Data
    altitudes = np.linspace(0, max_alt_km * 1000, 1000)
    alt_km = altitudes / 1000.0
    
    # 2. Extract Data
    temps = np.array([env.get_temperature(h) for h in altitudes])
    pressures = np.array([env.get_pressure(h) for h in altitudes])
    densities = np.array([env.get_density(h) for h in altitudes])
    viscosities = np.array([env.get_viscosity(t) for t in temps])
    
    # Extract Wind Data
    wind_vectors = np.array([env.wind_model(h) for h in altitudes])
    v_x, v_y = wind_vectors[:, 0], wind_vectors[:, 1]
    v_mag = np.linalg.norm(wind_vectors[:, :2], axis=1)

    # 3. Create Plots
    fig, axs = plt.subplots(2, 3, figsize=(16, 16), sharey=True)
    fig.suptitle(f'Comprehensive Environment Model (0 - {max_alt_km} km)', fontsize=18)

    # --- Row 1: Thermodynamics ---
    # Temperature
    axs[0, 0].plot(temps, alt_km, color='tab:red', lw=2)
    axs[0, 0].set_title('Temperature [K]')
    axs[0, 0].set_ylabel('Altitude [km]')
    axs[0, 0].grid(True, alpha=0.3)

    # Pressure (Log)
    axs[0, 1].semilogx(pressures, alt_km, color='tab:blue', lw=2)
    axs[0, 1].set_title('Pressure [Pa] (Log)')
    axs[0, 1].grid(True, which="both", alpha=0.3)

    # Density (Log)
    axs[0, 2].semilogx(densities, alt_km, color='tab:green', lw=2)
    axs[0, 2].set_title('Density [kg/m³] (Log)')
    axs[0, 2].grid(True, which="both", alpha=0.3)

    # --- Row 2: Physics & Wind ---
    # Viscosity
    axs[1, 0].plot(viscosities, alt_km, color='tab:orange', lw=2)
    axs[1, 0].set_title('Dynamic Viscosity [Pa·s]')
    axs[1, 0].set_xlabel('$\mu$')
    axs[1, 0].set_ylabel('Altitude [km]')
    axs[1, 0].grid(True, alpha=0.3)

    # Wind Components
    axs[1, 1].plot(v_x, alt_km, label='$V_x$', alpha=0.8)
    axs[1, 1].plot(v_y, alt_km, label='$V_y$', alpha=0.8)
    axs[1, 1].set_title('Wind Velocity Components [m/s]')
    axs[1, 1].legend()
    axs[1, 1].grid(True, alpha=0.3)

    # Total Wind Speed
    axs[1, 2].fill_betweenx(alt_km, 0, v_mag, color='tab:purple', alpha=0.2)
    axs[1, 2].plot(v_mag, alt_km, color='tab:purple', lw=2)
    axs[1, 2].set_title('Total Wind Speed [m/s]')
    axs[1, 2].grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


