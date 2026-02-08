import numpy as np
import matplotlib.pyplot as plt
from solver_quat import quat_to_dcm_C_IB


BRIGHT = {
    "cyan":   "#00FFFF",
    "green":  "#00FF7F",
    "red":    "#FF4C4C",
    "orange": "#FFA500",
    "blue":   "#1E90FF",
    "purple": "#DA70D6",
    "yellow": "#FFD700",
    "white":  "#FFFFFF"
}



def dark_axes(ax):
        ax.set_facecolor("black")

        # Spines
        for spine in ax.spines.values():
            spine.set_color("white")

        # Ticks
        ax.tick_params(colors="white", which="both")

        # Labels and title
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")

        # Grid
        ax.grid(True, color="gray", alpha=0.25)


class SixDOFPlotter:
    """
    Post-processing and plotting utilities for SixDOFSimulator.

    Correctly computes:
    - Euler angles from quaternions (ZYX)
    - Body–velocity misalignment angle (NOT classical AoA)
    - Body x-axis vs inertial DOWN angle (using quaternion DCM, no Euler rebuild)
    """

    def __init__(self, results: dict):
        if results is None or len(results) == 0:
            raise ValueError("SixDOFPlotter: `results` is empty or None.")
        self.r = results

        if 'phi' not in self.r and 'q0' in self.r:
            self._convert_quat_to_euler()



    # ==========================================================
    # Quaternion → Euler (ZYX)
    # ==========================================================
    def _convert_quat_to_euler(self):
        q0 = self.r['q0']
        q1 = self.r['q1']
        q2 = self.r['q2']
        q3 = self.r['q3']

        n = len(q0)
        phi = np.zeros(n)
        theta = np.zeros(n)
        psi = np.zeros(n)

        for i in range(n):
            qi = np.array([q0[i], q1[i], q2[i], q3[i]])
            qi /= np.linalg.norm(qi)

            C_IB = quat_to_dcm_C_IB(qi)

            # ZYX (yaw–pitch–roll)
            theta[i] = np.arcsin(-C_IB[2, 0])
            phi[i]   = np.arctan2(C_IB[2, 1], C_IB[2, 2])
            psi[i]   = np.arctan2(C_IB[1, 0], C_IB[0, 0])

        self.r['phi'] = phi
        self.r['theta'] = theta
        self.r['psi'] = psi

    # ==========================================================
    # Autoscaling helpers
    # ==========================================================
    @staticmethod
    def _autoscale_generic(ax, data, margin_factor=1.2, min_span=0.0):
        data = np.asarray(data).ravel()
        data = data[~np.isnan(data)]
        if data.size == 0:
            return

        dmin = np.min(data)
        dmax = np.max(data)
        spread = dmax - dmin

        span = max(spread / 2.0, min_span)
        center = 0.5 * (dmin + dmax)

        if span == 0.0:
            span = min_span if min_span > 0 else 1e-3

        span *= margin_factor
        ax.set_ylim(center - span, center + span)

    @classmethod
    def _autoscale_angle_axis(cls, ax, data_deg, margin_factor=1.2, min_span_deg=0.5):
        cls._autoscale_generic(ax, data_deg, margin_factor, min_span_deg)

    @classmethod
    def _autoscale_distance_axis(cls, ax, data_m, margin_factor=1.2, min_span_m=1.0):
        cls._autoscale_generic(ax, data_m, margin_factor, min_span_m)

    @classmethod
    def _autoscale_default_axis(cls, ax, data, margin_factor=1.2):
        cls._autoscale_generic(ax, data, margin_factor, 0.0)

    def plot_results(self):
        r = self.r

        # Time
        t = r['time']

        # -------------------------------
        # STATES (no rounding)
        # -------------------------------
        u = r['u']
        v = r['v']
        w = r['w']

        p = r['p']
        q = r['q']
        r_rate = r['r']

        x = r['x']
        y = r['y']
        z = r['z']

        altitude = r['altitude']
        density  = r['density']
        velocity = r['velocity']

        # -------------------------------
        # DERIVED QUANTITIES
        # -------------------------------
        omega_mag = np.sqrt(p**2 + q**2 + r_rate**2)

        Vmag = np.sqrt(u**2 + v**2 + w**2)
        body_vel_angle = np.full_like(Vmag, np.nan)

        valid = Vmag > 1.0
        cosang = np.clip(u[valid] / Vmag[valid], -1.0, 1.0)
        body_vel_angle[valid] = np.arccos(cosang)

        body_vel_deg = np.rad2deg(body_vel_angle)

        # Body X-axis vs inertial DOWN
        nose_angle_down = np.zeros(len(t))
        for i in range(len(t)):
            qi = np.array([
                r['q0'][i],
                r['q1'][i],
                r['q2'][i],
                r['q3'][i]
            ])
            qi /= np.linalg.norm(qi)

            C_IB = quat_to_dcm_C_IB(qi)
            ex_b_I = C_IB @ np.array([1.0, 0.0, 0.0])
            cosang = np.clip(ex_b_I @ np.array([0.0, 0.0, 1.0]), -1.0, 1.0)
            nose_angle_down[i] = np.arccos(cosang)

        nose_deg = np.rad2deg(nose_angle_down)

        # Angular rates in deg/s
        p_deg = np.rad2deg(p)
        q_deg = np.rad2deg(q)
        r_deg = np.rad2deg(r_rate)

        # -------------------------------
        # PLOTTING
        # -------------------------------
        fig = plt.figure(figsize=(14, 16))
        fig.patch.set_facecolor("black")

        # Row 1
        ax = plt.subplot(4, 3, 1)
        ax.plot(t, altitude, color=BRIGHT["cyan"], linewidth=2)
        ax.set_title("Altitude vs Time")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Altitude [m]")
        dark_axes(ax)

        ax = plt.subplot(4, 3, 2)
        ax.plot(t, density, color=BRIGHT["green"], linewidth=2)
        ax.set_title("Air Density vs Time")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("ρ [kg/m³]")
        dark_axes(ax)

        ax = plt.subplot(4, 3, 3)
        ax.plot(t, u, label="u", color=BRIGHT["cyan"])
        ax.plot(t, v, label="v", color=BRIGHT["orange"])
        ax.plot(t, w, label="w", color=BRIGHT["green"])
        ax.set_title("Body Velocities")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Velocity [m/s]")
        ax.legend(facecolor="black", edgecolor="white", labelcolor="white")
        dark_axes(ax)

        # Row 2
        ax = plt.subplot(4, 3, 4)
        ax.plot(t, p_deg, label="p", color=BRIGHT["cyan"])
        ax.plot(t, q_deg, label="q", color=BRIGHT["orange"])
        ax.plot(t, r_deg, label="r", color=BRIGHT["green"])
        ax.set_title("Angular Rates")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Rate [deg/s]")
        ax.legend(facecolor="black", edgecolor="white", labelcolor="white")
        dark_axes(ax)

        ax = plt.subplot(4, 3, 5)
        ax.plot(t, x, label="x", color=BRIGHT["cyan"])
        ax.plot(t, y, label="y", color=BRIGHT["orange"])
        ax.plot(t, z, label="z (down)", color=BRIGHT["green"])
        ax.set_title("Inertial Position")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Position [m]")
        ax.legend(facecolor="black", edgecolor="white", labelcolor="white")
        dark_axes(ax)

        ax = plt.subplot(4, 3, 6)
        ax.plot(t, velocity, color=BRIGHT["yellow"], linewidth=2)
        ax.set_title("Total Airspeed")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("V [m/s]")
        dark_axes(ax)

        # Row 3
        ax = plt.subplot(4, 3, 7)
        ax.plot(x, altitude, color=BRIGHT["cyan"])
        ax.set_title("X vs Altitude")
        ax.set_xlabel("Downrange X [m]")
        ax.set_ylabel("Altitude [m]")
        dark_axes(ax)

        ax = plt.subplot(4, 3, 8)
        ax.plot(y, altitude, color=BRIGHT["orange"])
        ax.set_title("Y vs Altitude")
        ax.set_xlabel("Crossrange Y [m]")
        ax.set_ylabel("Altitude [m]")
        dark_axes(ax)

        ax = plt.subplot(4, 3, 9)
        ax.plot(t, omega_mag, color=BRIGHT["purple"])
        ax.set_title("Angular Rate Magnitude ||ω||")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("[rad/s]")
        dark_axes(ax)

        # Row 4
        ax = plt.subplot(4, 3, 10)
        ax.plot(t, body_vel_deg, color=BRIGHT["cyan"])
        ax.set_title("Body X vs Velocity")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Angle [deg]")
        dark_axes(ax)

        ax = plt.subplot(4, 3, 11)
        ax.plot(t, nose_deg, color=BRIGHT["orange"])
        ax.set_title("Body X vs Inertial Down")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Angle [deg]")
        dark_axes(ax)

        plt.subplot(4, 3, 12).axis("off")

        plt.tight_layout()
        plt.show()



    def plot_mach(self):
        """Plot Mach number vs time."""
        r = self.r

        if "Mach" not in r:
            raise KeyError("Mach not found in results.")

        t = r["time"]
        Mach = r["Mach"]

        plt.figure(figsize=(10, 4), facecolor="black")
        ax = plt.gca()
        ax.plot(t, Mach, color=BRIGHT["cyan"], linewidth=2)
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Mach [-]")
        ax.set_title("Mach Number vs Time")
        dark_axes(ax)
        plt.tight_layout()
        plt.show()


    def plot_mach_vs_altitude(self):
        """Plot Mach number vs altitude."""
        r = self.r

        if "Mach" not in r:
            raise KeyError("Mach not found in results.")

        Mach = r["Mach"]
        altitude = r["altitude"]


        plt.figure(figsize=(6, 8), facecolor="black")
        ax = plt.gca()
        ax.plot(Mach, altitude, color=BRIGHT["cyan"], linewidth=2)
        ax.set_xlabel("Mach [-]")
        ax.set_ylabel("Altitude [m]")
        ax.set_title("Mach vs Altitude")
        ax.invert_yaxis()
        dark_axes(ax)
        plt.tight_layout()
        plt.show()



    def plot_temperature(self):
        """Plot atmospheric temperature vs time (dark theme)."""
        r = self.r

        if "temperature" not in r:
            raise KeyError("Temperature not found in results.")

        t = r["time"]
        T = r["temperature"]

        plt.figure(figsize=(10, 4), facecolor="black")
        ax = plt.gca()

        ax.plot(t, T, color=BRIGHT["yellow"], linewidth=2)
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Temperature [K]")
        ax.set_title("Atmospheric Temperature vs Time")

        dark_axes(ax)
        plt.tight_layout()
        plt.show()



    def plot_temperature_vs_altitude(self):
        """Plot atmospheric temperature vs altitude (dark theme)."""
        r = self.r

        if "temperature" not in r:
            raise KeyError("Temperature not found in results.")

        T = r["temperature"]
        altitude = r["altitude"]

        plt.figure(figsize=(6, 8), facecolor="black")
        ax = plt.gca()

        ax.plot(T, altitude, color=BRIGHT["orange"], linewidth=2)
        ax.set_xlabel("Temperature [K]")
        ax.set_ylabel("Altitude [m]")
        ax.set_title("Temperature vs Altitude")
        ax.invert_yaxis()

        dark_axes(ax)
        plt.tight_layout()
        plt.show()


    def plot_mach_and_heating(self):
        """Plot Mach number and heat rate vs time with peak heating annotation."""

        r = self.r

        if "Mach" not in r or "heat_rate" not in r:
            raise KeyError("Mach or heat_rate not found in results.")

        t = r["time"]
        Mach = r["Mach"]
        qdot = r["heat_rate"]

        # -------------------------------------------------
        # Peak heating
        # -------------------------------------------------
        idx_peak = np.argmax(qdot)
        t_peak = t[idx_peak]
        qdot_peak = qdot[idx_peak]
        Mach_peak = Mach[idx_peak]

        # -------------------------------------------------
        # Figure & axes
        # -------------------------------------------------
        fig, ax1 = plt.subplots(figsize=(12, 4))
        fig.patch.set_facecolor("black")
        ax1.set_facecolor("black")

        # -------------------------------------------------
        # Mach plot
        # -------------------------------------------------
        ax1.plot(t, Mach, color=BRIGHT["cyan"], linewidth=2.5, label="Mach")
        ax1.set_xlabel("Time [s]", color="white")
        ax1.set_ylabel("Mach [-]", color=BRIGHT["cyan"])
        ax1.tick_params(axis="x", colors="white")
        ax1.tick_params(axis="y", labelcolor=BRIGHT["cyan"])

        # -------------------------------------------------
        # Heat rate (twin axis)
        # -------------------------------------------------
        ax2 = ax1.twinx()
        ax2.plot(t, qdot, color=BRIGHT["red"], linewidth=2.5, label="Heat Rate")
        ax2.set_ylabel("Heat Rate [W/m²]", color=BRIGHT["red"])
        ax2.tick_params(axis="y", labelcolor=BRIGHT["red"])

        # -------------------------------------------------
        # Peak heating marker
        # -------------------------------------------------
        ax1.axvline(
            t_peak,
            color="white",
            linestyle="--",
            linewidth=1.5,
            alpha=0.8
        )

        # Marker points
        ax2.scatter(
            t_peak,
            qdot_peak,
            color=BRIGHT["red"],
            s=70,
            zorder=5
        )

        ax1.scatter(
            t_peak,
            Mach_peak,
            color=BRIGHT["cyan"],
            s=70,
            zorder=5
        )

        # -------------------------------------------------
        # Annotation box
        # -------------------------------------------------
        annotation_text = (
            f"Peak Heating\n"
            f"t = {t_peak:.1f} s\n"
            f"q̇ = {qdot_peak:,.2e} W/m²\n"
            f"Mach = {Mach_peak:.2f}"
        )

        ax1.text(
        0.98, 0.95,
        annotation_text,
        transform=ax1.transAxes,
        fontsize=10,
        color="white",
        verticalalignment="top",
        horizontalalignment="right",
        bbox=dict(
            boxstyle="round",
            facecolor="black",
            edgecolor="white",
            alpha=0.85
        )
    )


        # -------------------------------------------------
        # Grid (more visible)
        # -------------------------------------------------
        ax1.grid(
            True,
            which="major",
            color="white",
            alpha=0.35,
            linewidth=0.8
        )
        ax1.minorticks_on()
        ax1.grid(
            True,
            which="minor",
            color="gray",
            alpha=0.25,
            linestyle=":"
        )

        # -------------------------------------------------
        # Title
        # -------------------------------------------------
        ax1.set_title(
            "Mach Number and Aerothermal Heating vs Time",
            color="white",
            pad=12
        )

        # Axis spines
        for ax in (ax1, ax2):
            for spine in ax.spines.values():
                spine.set_color("white")

        plt.tight_layout()
        plt.show()
