import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from collections.abc import Iterable
import cartopy.crs as ccrs
import cartopy.feature as cfeature


"""
solver_quat.py
==============

Quaternion-based 6-DOF atmospheric entry solver.

This module provides:
- Quaternion and frame utility functions
- Full 6-DOF rigid-body dynamics with atmosphere, wind, parachutes
- Numerical integration using SciPy solve_ivp
- Post-processing, diagnostics, and visualization tools

Coordinate Conventions:
-----------------------
Inertial frame : NED (North-East-Down)
Body frame     : x-forward, y-right, z-down
Wind frame     : x-along relative wind, y-right, z-down

Attitude:
---------
- Quaternion represents BODY → INERTIAL rotation
- Quaternion format: [q0, q1, q2, q3] (scalar-first)

Intended Use:
-------------
- Capsule atmospheric reentry simulations
- GNC algorithm development
- Trajectory dispersion and landing analysis
"""


# =============================================================================
# QUATERNION & FRAME UTILITIES
# =============================================================================

def euler_zyx_to_quat(phi, theta, psi):
    """
    Convert ZYX Euler angles to quaternion.

    Rotation sequence:
    - Yaw   (Z)
    - Pitch (Y)
    - Roll  (X)
    """
    cy, sy = np.cos(psi / 2),   np.sin(psi / 2)
    cp, sp = np.cos(theta / 2), np.sin(theta / 2)
    cr, sr = np.cos(phi / 2),   np.sin(phi / 2)

    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy
    ], dtype=float)


def quat_to_dcm_C_IB(q):
    """
    Convert quaternion to Direction Cosine Matrix (BODY → INERTIAL).
    """
    q0, q1, q2, q3 = q
    return np.array([
        [1 - 2*(q2*q2 + q3*q3), 2*(q1*q2 - q0*q3),   2*(q1*q3 + q0*q2)],
        [2*(q1*q2 + q0*q3),     1 - 2*(q1*q1 + q3*q3), 2*(q2*q3 - q0*q1)],
        [2*(q1*q3 - q0*q2),     2*(q2*q3 + q0*q1),   1 - 2*(q1*q1 + q2*q2)]
    ])


def wind_to_body_dcm(V_air_B):
    """
    Construct WIND → BODY DCM based on relative velocity.

    Wind axes:
    - x_w : aligned with relative wind
    - y_w : perpendicular to x_w and body-Z
    - z_w : completes right-handed frame
    """
    V = np.linalg.norm(V_air_B)
    if V < 1e-6:
        return np.eye(3)

    xw = V_air_B / V
    z_body = np.array([0.0, 0.0, 1.0])

    # Avoid singularity for near-vertical flow
    if abs(np.dot(xw, z_body)) > 0.95:
        z_body = np.array([0.0, 1.0, 0.0])

    yw = np.cross(z_body, xw)
    yw /= np.linalg.norm(yw)
    zw = np.cross(xw, yw)

    return np.vstack((xw, yw, zw)).T


def quat_align_x_to_velocity_ned(V_I):
    """
    Construct quaternion aligning BODY X-axis with inertial velocity.

    Used for initial attitude alignment.
    """
    V_I = np.asarray(V_I, dtype=float)
    Vmag = np.linalg.norm(V_I)
    if Vmag < 1e-9:
        raise ValueError("Velocity vector is zero")

    x_I = V_I / Vmag
    z_ref = np.array([0.0, 0.0, 1.0])

    if abs(np.dot(x_I, z_ref)) > 0.95:
        z_ref = np.array([0.0, 1.0, 0.0])

    y_I = np.cross(z_ref, x_I)
    y_I /= np.linalg.norm(y_I)
    z_I = np.cross(x_I, y_I)

    C_IB = np.column_stack((x_I, y_I, z_I))

    tr = np.trace(C_IB)
    q0 = 0.5 * np.sqrt(1.0 + tr)
    q1 = (C_IB[2, 1] - C_IB[1, 2]) / (4 * q0)
    q2 = (C_IB[0, 2] - C_IB[2, 0]) / (4 * q0)
    q3 = (C_IB[1, 0] - C_IB[0, 1]) / (4 * q0)

    q = np.array([q0, q1, q2, q3])
    return q / np.linalg.norm(q)


def inertial_velocity_from_quat(u, v, w, q0, q1, q2, q3):
    """
    Transform body-frame velocity to inertial frame using quaternion.
    """
    Vx = (1 - 2*(q2*q2 + q3*q3))*u + 2*(q1*q2 - q0*q3)*v + 2*(q1*q3 + q0*q2)*w
    Vy = 2*(q1*q2 + q0*q3)*u + (1 - 2*(q1*q1 + q3*q3))*v + 2*(q2*q3 - q0*q1)*w
    Vz = 2*(q1*q3 - q0*q2)*u + 2*(q2*q3 + q0*q1)*v + (1 - 2*(q1*q1 + q2*q2))*w
    return Vx, Vy, Vz


def ned_to_plot(v):
    """
    Convert NED vector to plotting convention (Z-up).
    """
    return np.array([v[0], v[1], -v[2]])


def quat_from_flight_path_angle(gamma, heading=0.0, degrees=True):
    """
    Construct quaternion from flight-path angle and heading.

    Rotation sequence:
    1. Yaw about inertial Z (heading)
    2. Pitch about body Y (gamma)
    """
    if degrees:
        gamma = np.deg2rad(gamma)
        heading = np.deg2rad(heading)

    half_psi = 0.5 * heading
    q_yaw = np.array([np.cos(half_psi), 0.0, 0.0, np.sin(half_psi)])

    half_gamma = 0.5 * gamma
    q_pitch = np.array([np.cos(half_gamma), 0.0, np.sin(half_gamma), 0.0])

    w1, x1, y1, z1 = q_yaw
    w2, x2, y2, z2 = q_pitch

    q = np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])

    return q / np.linalg.norm(q)


def rot_x(mu):
    """
    Rotation matrix about WIND X-axis (bank angle).
    """
    c = np.cos(mu)
    s = np.sin(mu)
    return np.array([
        [1.0, 0.0, 0.0],
        [0.0,  c,  s],
        [0.0, -s,  c]
    ])


def ned_to_latlon(x_north, y_east, lat0_deg, lon0_deg):
    """
    Convert NED displacement to latitude/longitude.
    Flat-Earth approximation.
    """
    R_e = 6371000.0
    lat0 = np.deg2rad(lat0_deg)
    lon0 = np.deg2rad(lon0_deg)

    lat = lat0 + x_north / R_e
    lon = lon0 + y_east / (R_e * np.cos(lat0))

    return np.rad2deg(lat), np.rad2deg(lon)


# =============================================================================
# 6-DOF DYNAMICS
# =============================================================================

def dynamics_6dof(t, X, capsule, env, parachutes):
    """
    Full rigid-body 6-DOF equations of motion.

    State Vector:
    -------------
    X = [
        u, v, w,            # Body-frame velocities
        p, q, r,            # Body angular rates
        q0, q1, q2, q3,     # Quaternion (BODY → INERTIAL)
        x, y, z             # Inertial position (NED)
    ]
    """

    # --- State unpacking ---
    u, v, w = X[0:3]
    p, q, r = X[3:6]
    q_vec   = X[6:10]
    x, y, z = X[10:13]

    altitude = -z

    rho = env.get_density(max(0.0, altitude))
    g   = env.get_gravity(altitude)

    # Direction cosine matrices
    C_IB = quat_to_dcm_C_IB(q_vec)
    C_BI = C_IB.T

    V_body = np.array([u, v, w])
    omega  = np.array([p, q, r])

    # --------------------------------------------------
    # GRAVITY (expressed in BODY frame)
    # --------------------------------------------------
    g_B = C_BI @ np.array([0.0, 0.0, g])
    F_grav = capsule.mass * g_B

    # --------------------------------------------------
    # WIND-AWARE AERODYNAMICS
    # --------------------------------------------------
    V_wind_I = env.get_wind_velocity(altitude)
    V_wind_B = C_BI @ V_wind_I
    V_air_B  = V_body - V_wind_B
    V_air    = np.linalg.norm(V_air_B)

    # Mach number
    T = env.get_temperature(altitude)
    a = np.sqrt(1.4 * env.R * T)
    Mach = V_air / max(a, 1e-3)

    if V_air < 0.5:
        F_aero_B = np.zeros(3)
        M_aero_B = np.zeros(3)
    else:
        C_WB = wind_to_body_dcm(V_air_B)

        F_wind, M_body = capsule.compute_aerodynamic_forces_and_moments(
            V_air_B, omega, rho, Mach, C_WB
        )

        # Apply bank angle in WIND frame
        C_bank = rot_x(capsule.bank_angle)
        F_wind = C_bank @ F_wind

        F_aero_B = C_WB @ F_wind
        M_aero_B = M_body

    # --------------------------------------------------
    # PARACHUTES
    # --------------------------------------------------
    F_chute = np.zeros(3)
    M_chute = np.zeros(3)

    for chute in parachutes:
        chute.update_state(altitude, t)
        if chute.deployed:
            F_c = chute.get_drag_vector(V_air_B, rho, time=t)
            F_chute += F_c
            M_chute += np.cross(chute.r_attach, F_c)

    # --------------------------------------------------
    # TOTAL FORCES & MOMENTS
    # --------------------------------------------------
    F_total = F_aero_B + F_grav + F_chute
    M_total = M_aero_B + M_chute

    Xf, Yf, Zf = F_total
    L, M, N    = M_total

    m = capsule.mass
    Ix, Iy, Iz = capsule.I

    # --------------------------------------------------
    # TRANSLATIONAL DYNAMICS (BODY FRAME)
    # --------------------------------------------------
    Re = 6371000.0
    R_eff = Re + altitude

    V_I = C_IB @ V_body
    V_horiz_sq = V_I[0]**2 + V_I[1]**2
    a_centrifugal_I = np.array([0, 0, -V_horiz_sq / R_eff])
    a_centrifugal_B = C_BI @ a_centrifugal_I

    udot = (r*v - q*w) + (F_aero_B[0] + F_chute[0]) / m + g_B[0] + a_centrifugal_B[0]
    vdot = (p*w - r*u) + (F_aero_B[1] + F_chute[1]) / m + g_B[1] + a_centrifugal_B[1]
    wdot = (q*u - p*v) + (F_aero_B[2] + F_chute[2]) / m + g_B[2] + a_centrifugal_B[2]

    # --------------------------------------------------
    # ROTATIONAL DYNAMICS (Euler equations)
    # --------------------------------------------------
    pdot = (L + (Iy - Iz)*q*r) / Ix
    qdot = (M + (Iz - Ix)*r*p) / Iy
    rdot = (N + (Ix - Iy)*p*q) / Iz

    # --------------------------------------------------
    # QUATERNION KINEMATICS
    # --------------------------------------------------
    Omega = np.array([
        [0, -p, -q, -r],
        [p,  0,  r, -q],
        [q, -r,  0,  p],
        [r,  q, -p,  0]
    ])
    qdot_vec = 0.5 * Omega @ q_vec

    # --------------------------------------------------
    # POSITION KINEMATICS
    # --------------------------------------------------
    xdot, ydot, zdot = V_I

    return np.hstack([
        udot, vdot, wdot,
        pdot, qdot, rdot,
        qdot_vec,
        xdot, ydot, zdot
    ])


# =============================================================================
# SIMULATOR CLASS
# =============================================================================

class SixDOFSimulator:
    """
    Quaternion-based 6-DOF simulation wrapper.

    Responsibilities:
    -----------------
    - Manage integration
    - Handle events (ground impact)
    - Store and post-process results
    - Provide visualization utilities
    """

    def __init__(self, capsule, environment, parachutes=None):
        self.capsule = capsule
        self.env = environment
        self.parachutes = list(parachutes) if isinstance(parachutes, Iterable) else []
        self.sol = None
        self.results = {}

    def dynamics(self, t, X):
        return dynamics_6dof(t, X, self.capsule, self.env, self.parachutes)

    def ground_event(self, t, X):
        """
        Event function: terminate integration at ground impact.
        """
        return X[12]

    ground_event.terminal = True
    ground_event.direction = 1

    def simulate(self, X0, t_span, max_step=2):
        """
        Run the 6-DOF simulation.
        """
        for chute in self.parachutes:
            chute.reset()

        # Normalize quaternion once
        X0[6:10] /= np.linalg.norm(X0[6:10])

        self.sol = solve_ivp(
            self.dynamics,
            t_span,
            X0,
            method="RK45",
            events=self.ground_event,
            max_step=max_step,
            rtol=3e-3,
            atol=1e-4
        )

        self._process_results()
        return self.sol
    
    ## ---------------------------------------------------- ##

    """ POST PROCESSING OF Solver Output """

    ## -----------------------------------------------------##

    def _process_results(self):
        """
        Post-process raw ODE solver output into physically meaningful,
        analysis-ready quantities.

        This method:
        - Extracts state histories from the integrator
        - Computes derived aerodynamic, kinematic, and thermal quantities
        - Stores all results in a structured dictionary (`self.results`)
        - Performs no plotting and no solver-side physics modification

        Design intent:
        --------------
        - This function is called exactly once per simulation
        - All downstream analysis and visualization must rely ONLY on
        `self.results`, never directly on `self.sol`
        """

        # Guard clause: nothing to process if solver was never run
        if self.sol is None:
            return

        # ==================================================================
        # RAW SOLVER OUTPUT
        # ==================================================================
        # Time vector [s]
        t = self.sol.t

        # State history matrix: shape (n_states, n_time)
        y = self.sol.y

        # ------------------------------------------------------------------
        # Unpack state vector (must match dynamics_6dof definition exactly)
        # ------------------------------------------------------------------
        # Body-frame translational velocities [m/s]
        u, v, w = y[0], y[1], y[2]

        # Body-frame angular rates [rad/s]
        p, q_rate, r = y[3], y[4], y[5]

        # Attitude quaternion (BODY → INERTIAL), scalar-first
        q0, q1, q2, q3 = y[6], y[7], y[8], y[9]

        # Inertial position in NED frame [m]
        x, y_pos, z = y[10], y[11], y[12]

        # ==================================================================
        # BASIC KINEMATICS & ATMOSPHERE
        # ==================================================================
        # Altitude above mean surface [m]
        # Convention: z is positive DOWN in NED
        altitude = -z

        # Body-frame speed magnitude [m/s]
        V = np.sqrt(u*u + v*v + w*w)

        # Atmospheric density along trajectory [kg/m^3]
        # Density model is clamped to non-negative altitude
        rho = np.array([
            self.env.get_density(max(0.0, h))
            for h in altitude
        ])

        # ==================================================================
        # INITIALIZE RESULTS DICTIONARY (CRITICAL)
        # ==================================================================
        # Results dictionary is recreated exactly once to avoid stale data
        self.results = {}

        self.results.update({
            # Time
            "time": t,

            # Body-frame velocities
            "u": u,
            "v": v,
            "w": w,

            # Angular rates
            "p": p,
            "q": q_rate,
            "r": r,

            # Quaternion attitude
            "q0": q0,
            "q1": q1,
            "q2": q2,
            "q3": q3,

            # Inertial position (NED)
            "x": x,
            "y": y_pos,
            "z": z,

            # Environment & kinematics
            "altitude": altitude,
            "velocity": V,
            "density": rho,
        })

        # ==================================================================
        # MACH NUMBER COMPUTATION
        # ==================================================================
        # Mach is computed explicitly instead of stored during integration
        # to keep the ODE system minimal and solver-stable
        Mach = np.zeros_like(t)

        for i in range(len(t)):
            # Local temperature [K]
            T = self.env.get_temperature(altitude[i])

            # Speed of sound [m/s] (ideal gas assumption)
            a = np.sqrt(1.4 * self.env.R * T)

            # Numerical guard against division by zero
            Mach[i] = V[i] / max(a, 1e-6)

        self.results["Mach"] = Mach

        # Store temperature profile explicitly for plotting/post-processing
        Temperature = np.array([
            self.env.get_temperature(h) for h in altitude
        ])
        self.results["temperature"] = Temperature

        # ==================================================================
        # AEROTHERMAL HEATING MODEL
        # ==================================================================
        # Convective heating: Sutton–Graves correlation
        # q̇ ∝ sqrt(ρ / R_n) * V^3
        k_sg = 1.83e-4                        # Sutton–Graves constant (SI)
        R_n  = 0.5 * self.capsule.d_ref       # Effective nose radius [m]

        q_conv = (
            k_sg *
            np.sqrt(rho / max(R_n, 1e-6)) *
            V**3
        )

        # ------------------------------------------------------------------
        # Turbulence / Reynolds-number correction (empirical)
        # ------------------------------------------------------------------
        # Dynamic viscosity from environment model
        mu = np.array([
            self.env.get_viscosity(temp) for temp in Temperature
        ])

        # Reynolds number based on reference diameter
        Re = (rho * V * self.capsule.d_ref) / mu

        # Empirical turbulence amplification factor
        F_turb = np.where(
            Re > 1e6,
            1.3 + 1.2 * (Re / 1e7),
            1.3
        )

        # Apply turbulence correction
        q_conv_corrected = q_conv * F_turb

        # ------------------------------------------------------------------
        # Radiative heating (simplified Earth-entry correlation)
        # ------------------------------------------------------------------
        # Extremely sensitive to velocity; kept separate for clarity
        C_rad = 1e-23  # Empirical Earth-air constant

        q_rad = (
            C_rad *
            (R_n**1.0) *
            (rho**1.2) *
            (V**8.5)
        )

        # Total heat rate [W/m^2]
        q_total = q_conv_corrected + q_rad
        self.results["heat_rate"] = q_total

        # ==================================================================
        # FLIGHT PATH ANGLE γ (FLAT-EARTH CONSISTENT)
        # ==================================================================
        # γ = atan( vertical inertial velocity / horizontal inertial velocity )
        gamma = np.zeros_like(t)

        for i in range(len(t)):
            # Transform body velocity → inertial frame
            Vx_I, Vy_I, Vz_I = inertial_velocity_from_quat(
                u[i], v[i], w[i],
                q0[i], q1[i], q2[i], q3[i]
            )

            # Horizontal speed magnitude
            Vh = max(np.sqrt(Vx_I**2 + Vy_I**2), 1e-6)

            # Sign convention: downward velocity gives negative γ
            gamma[i] = np.arctan2(-Vz_I, Vh)

        self.results["gamma"] = gamma

        # Integrated heat load [J/m^2]
        self.results["heat_load"] = np.cumsum(
            q_total * np.diff(t, prepend=t[0])
        )

        # ==================================================================
        # BODY-FRAME ACCELERATIONS (POST-HOC)
        # ==================================================================
        # Accelerations are recomputed from dynamics to avoid
        # contaminating the ODE state vector
        acc_u = np.zeros_like(t)
        acc_v = np.zeros_like(t)
        acc_w = np.zeros_like(t)
        acc_p = np.zeros_like(t)
        acc_q = np.zeros_like(t)
        acc_r = np.zeros_like(t)

        for i in range(len(t)):
            X = self.sol.y[:, i]
            Xdot = self.dynamics(t[i], X)

            acc_u[i] = Xdot[0]
            acc_v[i] = Xdot[1]
            acc_w[i] = Xdot[2]
            acc_p[i] = Xdot[3]
            acc_q[i] = Xdot[4]
            acc_r[i] = Xdot[5]

        self.results.update({
            "udot": acc_u,
            "vdot": acc_v,
            "wdot": acc_w,
            "pdot": acc_p,
            "qdot": acc_q,
            "rdot": acc_r,
        })

    def print_summary(self):
        """
        Print a concise but information-rich simulation summary.

        The summary reports:
        - Timeline milestones
        - Impact conditions
        - Peak aerodynamic / thermal quantities
        - Trajectory scale metrics

        Intended for quick validation and run-to-run comparison.
        """

        if not self.results:
            print("No simulation results available.")
            return

        r = self.results

        # ------------------------------------------------------------------
        # Time
        # ------------------------------------------------------------------
        t = r["time"]
        t_final = t[-1]

        # ------------------------------------------------------------------
        # Kinematics
        # ------------------------------------------------------------------
        V = r["velocity"]
        V_impact = V[-1]
        V_max = np.max(V)

        altitude = r["altitude"]
        alt_max = np.max(altitude)

        # ------------------------------------------------------------------
        # Atmosphere
        # ------------------------------------------------------------------
        rho = r["density"]
        rho_final = rho[-1]

        # ------------------------------------------------------------------
        # Thermal
        # ------------------------------------------------------------------
        heat_rate = r.get("heat_rate", None)
        heat_load = r.get("heat_load", None)

        if heat_rate is not None:
            qdot_max = np.max(heat_rate)
            t_qdot_max = t[np.argmax(heat_rate)]
        else:
            qdot_max = None
            t_qdot_max = None

        if heat_load is not None:
            q_total = heat_load[-1]
        else:
            q_total = None

        # ------------------------------------------------------------------
        # Trajectory displacement
        # ------------------------------------------------------------------
        x = r["x"]
        y = r["y"]

        downrange = x[-1] - x[0]
        crossrange = y[-1] - y[0]
        ground_range = np.sqrt(downrange**2 + crossrange**2)

        # ------------------------------------------------------------------
        # Output
        # ------------------------------------------------------------------
        print("=" * 72)
        print(" SIX-DOF ATMOSPHERIC ENTRY — SIMULATION SUMMARY")
        print("=" * 72)

        print("\n[ Timeline ]")
        print(f"  Total simulation time     : {t_final:8.2f} s")

        print("\n[ Impact Conditions ]")
        print(f"  Impact velocity           : {V_impact:8.2f} m/s")
        print(f"  Final atmospheric density : {rho_final:8.4f} kg/m³")

        print("\n[ Peak Conditions ]")
        print(f"  Maximum velocity          : {V_max:8.2f} m/s")
        print(f"  Maximum altitude          : {alt_max/1000:8.2f} km")

        if qdot_max is not None:
            print(f"  Peak convective heating   : {qdot_max:8.3e} W/m²")
            print(f"  Time of peak heating      : {t_qdot_max:8.2f} s")

        if q_total is not None:
            print(f"  Total heat load           : {q_total:8.3e} J/m²")

        print("\n[ Trajectory Scale ]")
        print(f"  Downrange displacement    : {downrange/1000:8.2f} km")
        print(f"  Crossrange displacement  : {crossrange/1000:8.2f} km")
        print(f"  Ground range              : {ground_range/1000:8.2f} km")

        print("=" * 72)



    ## ------------------------------------------------------------##
    """ TRAJECTORY PLOTTING FUNCTIONS """
    ## ------------------------------------------------------------##   


    def plot_initial_orientation(self, X0, scale=1.0):
        """
        Cinematic orientation visualization:
        - Black space background
        - Earth horizon disk
        - Separate inertial & body origins
        - Capsule geometry + vectors

        Inertial frame: NED
        Plot frame: X=North, Y=East, Z=Up
        """

        # -------------------------------------------------
        # Extract state
        # -------------------------------------------------
        u, v, w = X0[0:3]

        q = np.array(X0[6:10], dtype=float)
        q /= np.linalg.norm(q)

        C_IB = quat_to_dcm_C_IB(q)

        # -------------------------------------------------
        # Body axes (wind-consistent: -X)
        # -------------------------------------------------
        xb_I = -C_IB[:, 0]
        yb_I =  C_IB[:, 1]
        zb_I =  C_IB[:, 2]

        xb = ned_to_plot(xb_I)
        yb = ned_to_plot(yb_I)
        zb = ned_to_plot(zb_I)

        # -------------------------------------------------
        # Inertial axes
        # -------------------------------------------------
        xi = ned_to_plot(np.array([1, 0, 0]))
        yi = ned_to_plot(np.array([0, 1, 0]))
        zi = ned_to_plot(np.array([0, 0, 1]))

        # -------------------------------------------------
        # Gravity & velocity
        # -------------------------------------------------
        g_plot = ned_to_plot(np.array([0, 0, 1]))

        V_I = C_IB @ np.array([u, v, w])
        V_hat = V_I / max(np.linalg.norm(V_I), 1e-6)
        V_plot = ned_to_plot(V_hat)

        # -------------------------------------------------
        # Origins
        # -------------------------------------------------
        inertial_origin = np.zeros(3)
        body_origin = 0.4 * scale * xb

        # -------------------------------------------------
        # Figure / axes styling (SPACE)
        # -------------------------------------------------
        fig = plt.figure(figsize=(9, 9), facecolor="black")
        ax = fig.add_subplot(111, projection="3d")
        ax.set_facecolor("black")

        # Remove panes & ticks
        for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
            axis.set_pane_color((0, 0, 0, 0))
            axis.line.set_color("white")
            axis.set_ticks([])

        # -------------------------------------------------
        # Earth horizon (disk)
        # -------------------------------------------------
        R_earth = 8.0 * scale
        h_earth = -3.0 * scale   # below vehicle

        theta = np.linspace(0, 2*np.pi, 80)
        r = np.linspace(0, R_earth, 40)
        theta, r = np.meshgrid(theta, r)

        X = r * np.cos(theta)
        Y = r * np.sin(theta)
        Z = np.full_like(X, h_earth)

        ax.plot_surface(
            X, Y, Z,
            color="#0d47a1",
            alpha=0.35,
            linewidth=0,
            zorder=0
        )

        # Atmospheric rim
        ax.plot(
            R_earth * np.cos(theta[0]),
            R_earth * np.sin(theta[0]),
            np.full_like(theta[0], h_earth),
            color="#64b5f6",
            linewidth=2,
            alpha=0.6
        )

        # -------------------------------------------------
        # Inertial frame (muted)
        # -------------------------------------------------
        inertial_style = dict(color="0.7", linewidth=1.5,
                            linestyle="--", alpha=0.6)

        ax.quiver(*inertial_origin, *xi, **inertial_style)
        ax.quiver(*inertial_origin, *yi, **inertial_style)
        ax.quiver(*inertial_origin, *zi, **inertial_style)

        # -------------------------------------------------
        # Body frame (bold)
        # -------------------------------------------------
        ax.quiver(*body_origin, *(scale * xb),
                color="#ff5252", linewidth=4, label="Body X")

        ax.quiver(*body_origin, *(scale * yb),
                color="#69f0ae", linewidth=3, label="Body Y")

        ax.quiver(*body_origin, *(scale * zb),
                color="#448aff", linewidth=3, label="Body Z")

        # -------------------------------------------------
        # Velocity & gravity
        # -------------------------------------------------
        ax.quiver(*body_origin, *(scale * V_plot),
                color="#ffca28", linewidth=3, label="Velocity")

        ax.quiver(*body_origin, *(scale * g_plot),
                color="#ce93d8", linewidth=3,
                linestyle=":", label="Gravity")

        # -------------------------------------------------
        # Conical capsule geometry
        # -------------------------------------------------
        L = 0.3 * scale
        R = 0.4 * scale

        theta = np.linspace(0, 2*np.pi, 40)
        z = np.linspace(0, L, 25)
        theta, z = np.meshgrid(theta, z)

        x_c = -z
        y_c = R * (1 - z/L) * np.cos(theta)
        z_c = R * (1 - z/L) * np.sin(theta)

        cone_body = np.vstack([
            x_c.flatten(),
            y_c.flatten(),
            z_c.flatten()
        ])

        cone_I = C_IB @ cone_body
        cone_plot = np.array([
            body_origin + ned_to_plot(cone_I[:, i])
            for i in range(cone_I.shape[1])
        ])

        ax.plot_trisurf(
            cone_plot[:, 0],
            cone_plot[:, 1],
            cone_plot[:, 2],
            color="#d32f2f",
            alpha=0.45,
            linewidth=0
        )

        # -------------------------------------------------
        # View & limits
        # -------------------------------------------------
        ax.set_xlim(-2*scale, 2*scale)
        ax.set_ylim(-2*scale, 2*scale)
        ax.set_zlim(-2*scale, 2*scale)

        ax.set_title("Initial Orientation — Spaceframe View",
                    color="white", fontsize=14, pad=20)

        ax.legend(loc="upper left", facecolor="black",
                edgecolor="white", labelcolor="white")

        ax.set_box_aspect([1, 1, 1])
        plt.tight_layout()
        plt.show()

    
    def plot_trajectory_3d(self):
        """3D trajectory with black background and bright high-contrast colors."""

        if not self.results:
            print("No results to plot.")
            return

        import matplotlib.pyplot as plt

        r = self.results
        x = r['x'].astype(float)
        y = r['y'].astype(float)
        alt = (-r['z']).astype(float)

        # Start and impact points
        x0, y0, z0 = x[0], y[0], alt[0]
        xf, yf, zf = x[-1], y[-1], alt[-1]

        dx = xf - x0
        dy = yf - y0

        # =====================================================
        # FIGURE & AXES (BLACK BACKGROUND)
        # =====================================================
        fig = plt.figure(figsize=(20, 8), facecolor="black")
        ax = fig.add_subplot(111, projection="3d")
        ax.set_facecolor("black")

        # Pane colors (all black)
        ax.xaxis.set_pane_color((0, 0, 0, 1))
        ax.yaxis.set_pane_color((0, 0, 0, 1))
        ax.zaxis.set_pane_color((0, 0, 0, 1))

        # Axis lines
        ax.xaxis.line.set_color("white")
        ax.yaxis.line.set_color("white")
        ax.zaxis.line.set_color("white")

        # Tick colors
        ax.tick_params(colors="white")

        # =====================================================
        # TRAJECTORY (BRIGHT + GLOW)
        # =====================================================
        ax.plot(x, y, alt, color="#00FFFF", linewidth=6, alpha=0.25)  # glow
        ax.plot(x, y, alt, color="#00FFFF", linewidth=2.5, label="Trajectory")

        # Start & impact markers
        ax.scatter(x0, y0, z0, color="#00FF00", s=90, label="Start", depthshade=False)
        ax.scatter(xf, yf, zf, color="#FF3333", s=90, label="Impact", depthshade=False)

        # =====================================================
        # PROJECTION LINES
        # =====================================================
        ax.plot([x0, xf], [y0, y0], [z0, z0],
                linestyle="--", color="#1E90FF", linewidth=2.5, label="ΔX")

        ax.plot([xf, xf], [y0, yf], [z0, z0],
                linestyle="--", color="#FFA500", linewidth=2.5, label="ΔY")

        ax.plot([xf, xf], [yf, yf], [z0, zf],
                linestyle=":", color="#AAAAAA", linewidth=2)

        # =====================================================
        # ANNOTATIONS (BRIGHT TEXT)
        # =====================================================
        ax.text(x0, y0, z0,
                f" Start\n({x0:.1f}, {y0:.1f}, {z0:.1f})",
                color="#00FF00")

        ax.text(xf, yf, zf,
                f" Impact\n({xf:.1f}, {yf:.1f}, {zf:.1f})",
                color="#FF3333")

        ax.text((x0 + xf) / 2, y0, z0,
                f"ΔX = {dx:.1f} m",
                color="#1E90FF")

        ax.text(xf, (y0 + yf) / 2, z0,
                f"ΔY = {dy:.1f} m",
                color="#FFA500")

        # =====================================================
        # LABELS & VIEW
        # =====================================================
        ax.set_xlabel("X [m]", color="white")
        ax.set_ylabel("Y [m]", color="white")
        ax.set_zlabel("Altitude [m]", color="white")
        ax.set_title("3D Trajectory with Start–Impact Displacement",
                    color="white", pad=15)

        ax.view_init(elev=20, azim=-120)
        ax.grid(True, color="gray", alpha=0.25)

        # Legend styling
        leg = ax.legend(facecolor="black", edgecolor="white")
        for text in leg.get_texts():
            text.set_color("white")
        
        ax.set_box_aspect((1, 1, 1))

        plt.tight_layout()
        plt.show()

    def plot_ground_track_world(self, lat0_deg, lon0_deg, margin = 60):
        """
        Plot ground track on a real 2D world map using Cartopy,
        with bright colors, lat/lon gridlines, start/end coordinates,
        and net displacement.
        """

        if not self.results:
            print("No results to plot.")
            return

        import numpy as np
        import matplotlib.pyplot as plt
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

        # -------------------------------------------------
        # Extract trajectory (NED)
        # -------------------------------------------------
        x = self.results['x']   # North [m]
        y = self.results['y']   # East  [m]

        # -------------------------------------------------
        # Convert NED → Lat/Lon (small-angle approx)
        # -------------------------------------------------
        R_e = 6371000.0  # Earth radius [m]

        lat0 = np.deg2rad(lat0_deg)
        lon0 = np.deg2rad(lon0_deg)

        lat = lat0 + x / R_e
        lon = lon0 + y / (R_e * np.cos(lat0))

        lat = np.rad2deg(lat)
        lon = np.rad2deg(lon)

        # -------------------------------------------------
        # Start / End coordinates
        # -------------------------------------------------
        lat_start, lon_start = lat[0], lon[0]
        lat_end, lon_end = lat[-1], lon[-1]

        # -------------------------------------------------
        # Net displacement (great-circle)
        # -------------------------------------------------
        phi1, phi2 = np.deg2rad(lat_start), np.deg2rad(lat_end)
        dphi = np.deg2rad(lat_end - lat_start)
        dlambda = np.deg2rad(lon_end - lon_start)

        a = np.sin(dphi / 2)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2)**2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

        net_displacement_km = R_e * c / 1000.0

        # -------------------------------------------------
        # Create map
        # -------------------------------------------------
        fig = plt.figure(figsize=(15, 15), facecolor="black")
        ax = plt.axes(projection=ccrs.PlateCarree())
        ax.set_facecolor("black")

        # Brighter world features
        ax.add_feature(cfeature.LAND, facecolor="#2E7D32")
        ax.add_feature(cfeature.OCEAN, facecolor="#0A1A2F")
        ax.add_feature(cfeature.COASTLINE, edgecolor="#EEEEEE", linewidth=0.8)
        ax.add_feature(cfeature.BORDERS, edgecolor="#AAAAAA", linewidth=0.5)

        # -------------------------------------------------
        # Latitude / Longitude gridlines
        # -------------------------------------------------
        gl = ax.gridlines(
            crs=ccrs.PlateCarree(),
            draw_labels=True,
            linewidth=0.8,
            color="white",
            alpha=0.5,
            linestyle="--"
        )

        gl.top_labels = False
        gl.right_labels = False
        gl.xformatter = LONGITUDE_FORMATTER
        gl.yformatter = LATITUDE_FORMATTER

        gl.xlabel_style = {"color": "white", "fontsize": 10}
        gl.ylabel_style = {"color": "white", "fontsize": 10}

        # -------------------------------------------------
        # Plot trajectory (bright glow + core)
        # -------------------------------------------------
        ax.plot(
            lon, lat,
            color="#00FFFF",
            linewidth=6,
            alpha=0.25,
            transform=ccrs.PlateCarree(),
            zorder=2
        )

        ax.plot(
            lon, lat,
            color="#7CFFFF",
            linewidth=2.5,
            label="Ground Track",
            transform=ccrs.PlateCarree(),
            zorder=3
        )

        # Start & Impact points (high contrast)
        ax.scatter(
            lon_start, lat_start,
            color="#00FF3C",
            edgecolors="white",
            s=120,
            label="Start",
            transform=ccrs.PlateCarree(),
            zorder=5
        )

        ax.scatter(
            lon_end, lat_end,
            color="#FF2A2A",
            edgecolors="white",
            s=120,
            label="Impact",
            transform=ccrs.PlateCarree(),
            zorder=5
        )

        # -------------------------------------------------
        # Coordinate annotations
        # -------------------------------------------------
        ax.text(
            lon_start + 1.0, lat_start + 1.0,
            f"Start\nLat: {lat_start:.3f}°\nLon: {lon_start:.3f}°",
            color="#00FF3C",
            fontsize=11,
            transform=ccrs.PlateCarree(),
            bbox=dict(facecolor="black", alpha=0.7, edgecolor="white")
        )

        ax.text(
            lon_end + 1.0, lat_end + 1.0,
            f"Impact\nLat: {lat_end:.3f}°\nLon: {lon_end:.3f}°",
            color="#FF2A2A",
            fontsize=11,
            transform=ccrs.PlateCarree(),
            bbox=dict(facecolor="black", alpha=0.7, edgecolor="white")
        )

        # -------------------------------------------------
        # Net displacement info box
        # -------------------------------------------------
        ax.text(
            0.98, 0.02,
            f"Net Displacement\n{net_displacement_km:.1f} km",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=12,
            color="white",
            bbox=dict(facecolor="black", alpha=0.75, edgecolor="white")
        )

            # -------------------------------------------------
        # Auto-zoom extent around trajectory
        # -------------------------------------------------
        margin_deg = margin  # adjust as needed

        ax.set_extent([
            lon.min() - margin_deg,
            lon.max() + margin_deg,
            lat.min() - margin_deg,
            lat.max() + margin_deg
        ], crs=ccrs.PlateCarree())


        # -------------------------------------------------
        # Styling
        # -------------------------------------------------
        ax.set_title(
            "Reentry Ground Track",
            color="white",
            fontsize=15,
            pad=14
        )

        leg = ax.legend(facecolor="black", edgecolor="white", fontsize=11)
        for t in leg.get_texts():
            t.set_color("white")

        plt.tight_layout()
        plt.ion()

        plt.show()

    def plot_ground_track_ellipse(self, lat0_deg, lon0_deg, margin, ellipse_params=None):
        """
        Plot ground track on a real 2D world map using Cartopy,
        with optional landing ellipse centered at impact point.

        Additional features:
        - Impact latitude and longitude annotation
        - 3σ landing ellipse
        - 3σ major and minor axis directions
        - Numeric axis length annotations
        """

        if not self.results:
            print("No results to plot.")
            return

        import numpy as np
        import matplotlib.pyplot as plt
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

        # -------------------------------------------------
        # Extract trajectory (local NED)
        # -------------------------------------------------
        x = self.results['x']   # North [m]
        y = self.results['y']   # East  [m]

        # -------------------------------------------------
        # Convert NED → Latitude / Longitude
        # -------------------------------------------------
        R_e = 6371000.0
        lat0 = np.deg2rad(lat0_deg)
        lon0 = np.deg2rad(lon0_deg)

        lat = lat0 + x / R_e
        lon = lon0 + y / (R_e * np.cos(lat0))

        lat = np.rad2deg(lat)
        lon = np.rad2deg(lon)

        lat_start, lon_start = lat[0], lon[0]
        lat_end, lon_end = lat[-1], lon[-1]

        # -------------------------------------------------
        # Map setup
        # -------------------------------------------------
        fig = plt.figure(figsize=(15, 15), facecolor="black")
        ax = plt.axes(projection=ccrs.PlateCarree())
        ax.set_facecolor("black")

        ax.add_feature(cfeature.LAND, facecolor="#2E7D32")
        ax.add_feature(cfeature.OCEAN, facecolor="#0A1A2F")
        ax.add_feature(cfeature.COASTLINE, edgecolor="#EEEEEE", linewidth=0.8)
        ax.add_feature(cfeature.BORDERS, edgecolor="#AAAAAA", linewidth=0.5)

        gl = ax.gridlines(
            crs=ccrs.PlateCarree(),
            draw_labels=True,
            linewidth=0.8,
            color="white",
            alpha=0.5,
            linestyle="--"
        )
        gl.top_labels = False
        gl.right_labels = False
        gl.xformatter = LONGITUDE_FORMATTER
        gl.yformatter = LATITUDE_FORMATTER
        gl.xlabel_style = {"color": "white"}
        gl.ylabel_style = {"color": "white"}

        # -------------------------------------------------
        # Ground track
        # -------------------------------------------------
        ax.plot(lon, lat, color="#00FFFF", linewidth=6, alpha=0.25,
                transform=ccrs.PlateCarree())

        ax.plot(lon, lat, color="#7CFFFF", linewidth=2.5,
                label="Ground Track",
                transform=ccrs.PlateCarree())

        ax.scatter(lon_start, lat_start, color="#00FF3C", s=120,
                label="Start", transform=ccrs.PlateCarree())

        ax.scatter(lon_end, lat_end, color="#FF2A2A", s=120,
                label="Impact", transform=ccrs.PlateCarree())

        # -------------------------------------------------
        # Impact point annotation
        # -------------------------------------------------
        ax.text(
            lon_end + 0.15, lat_end + 0.15,
            f"Impact Point\nLat: {lat_end:.4f}°\nLon: {lon_end:.4f}°",
            color="white",
            fontsize=11,
            transform=ccrs.PlateCarree(),
            bbox=dict(facecolor="black", edgecolor="white", alpha=0.75)
        )

        # -------------------------------------------------
        # Landing ellipse and 3σ axes
        # -------------------------------------------------
        if ellipse_params is not None:

            sigma_major = ellipse_params["sigma_major"]
            sigma_minor = ellipse_params["sigma_minor"]
            angle = ellipse_params["angle_rad"]

            t = np.linspace(0, 2*np.pi, 500)

            ellipse_styles = {
                1: dict(color="#00FF7F", lw=3.0, alpha=0.90),
                2: dict(color="#FFD700", lw=2.5, alpha=0.90),
                3: dict(color="#FF4040", lw=3.0, alpha=0.95),
            }

            for k in [1, 2, 3]:
                a = k * sigma_major
                b = k * sigma_minor

                ellipse_NE = np.vstack([
                    a * np.cos(t),
                    b * np.sin(t)
                ])

                R = np.array([
                    [np.cos(angle), -np.sin(angle)],
                    [np.sin(angle),  np.cos(angle)]
                ])

                ellipse_NE = R @ ellipse_NE

                lat_e = lat_end + (ellipse_NE[0] / R_e) * 180 / np.pi
                lon_e = lon_end + (ellipse_NE[1] / (R_e * np.cos(np.deg2rad(lat_end)))) * 180 / np.pi

                ax.plot(
                    lon_e, lat_e,
                    transform=ccrs.PlateCarree(),
                    label=f"{k}σ Landing Ellipse",
                    zorder=6 + k,
                    **ellipse_styles[k]
                )

            # -----------------------------
            # 3σ major and minor axis lines
            # -----------------------------
            a3 = 3.0 * sigma_major
            b3 = 3.0 * sigma_minor

            major_NE = a3 * np.array([np.cos(angle), np.sin(angle)])
            minor_NE = b3 * np.array([-np.sin(angle), np.cos(angle)])

            def ne_to_latlon(dN, dE):
                dlat = (dN / R_e) * 180 / np.pi
                dlon = (dE / (R_e * np.cos(np.deg2rad(lat_end)))) * 180 / np.pi
                return dlat, dlon

            dlat_M, dlon_M = ne_to_latlon(major_NE[0], major_NE[1])
            dlat_m, dlon_m = ne_to_latlon(minor_NE[0], minor_NE[1])

            ax.plot(
                [lon_end - dlon_M, lon_end + dlon_M],
                [lat_end - dlat_M, lat_end + dlat_M],
                color="#FF4040", linewidth=2.5,
                transform=ccrs.PlateCarree(),
                label="3σ Major Axis"
            )

            ax.plot(
                [lon_end - dlon_m, lon_end + dlon_m],
                [lat_end - dlat_m, lat_end + dlat_m],
                color="#FFD700", linewidth=2.5,
                transform=ccrs.PlateCarree(),
                label="3σ Minor Axis"
            )

            ax.text(
                lon_end, lat_end - 0.25,
                f"3σ Major: {a3:.0f} m\n3σ Minor: {b3:.0f} m",
                color="white",
                fontsize=11,
                ha="center",
                transform=ccrs.PlateCarree(),
                bbox=dict(facecolor="black", edgecolor="white", alpha=0.75)
            )

        # -------------------------------------------------
        # View extent (centered at impact)
        # -------------------------------------------------
        view_radius_m = margin * 1000.0  # margin given in km

        dlat = (view_radius_m / R_e) * 180 / np.pi
        dlon = (view_radius_m / (R_e * np.cos(np.deg2rad(lat_end)))) * 180 / np.pi

        ax.set_extent(
            [
                lon_end - dlon,
                lon_end + dlon,
                lat_end - dlat,
                lat_end + dlat
            ],
            crs=ccrs.PlateCarree()
        )

        ax.set_title(
            "Reentry Ground Track with 3σ Landing Ellipse",
            color="white",
            fontsize=15
        )

        leg = ax.legend(facecolor="black", edgecolor="white")
        for txt in leg.get_texts():
            txt.set_color("white")

        plt.tight_layout()
        plt.show()



    def plot_flight_path_angle(self, degrees=True):
        if not self.results:
            print("No results to plot.")
            return

        t = self.results["time"]
        gamma = self.results["gamma"]

        if degrees:
            gamma = np.rad2deg(gamma)
            ylabel = "Flight Path Angle γ [deg]"
        else:
            ylabel = "Flight Path Angle γ [rad]"

        plt.figure(figsize=(12, 4), facecolor="black")
        ax = plt.gca()
        ax.set_facecolor("black")

        ax.plot(t, gamma, color="#00FFFF", linewidth=2.5)

        ax.set_xlabel("Time [s]", color="white")
        ax.set_ylabel(ylabel, color="white")
        ax.set_title("Flight Path Angle vs Time", color="white", pad=10)

        ax.tick_params(colors="white")
        ax.grid(True, color="gray", alpha=0.25)

        for spine in ax.spines.values():
            spine.set_color("white")

        plt.tight_layout()
        plt.show()



    def plot_alpha_beta(self, degrees=True):
        """Plot angle of attack (alpha) and sideslip (beta) vs time (dark theme)."""

        if not self.results:
            print("No results to plot.")
            return

        r = self.results
        t = r["time"]

        u = r["u"]
        v = r["v"]
        w = r["w"]

        V = np.sqrt(u*u + v*v + w*w)
        V = np.clip(V, 1e-6, None)

        # Wind-relative angles
        alpha = np.arctan2(w, -u)
        beta  = np.arcsin(np.clip(v / V, -1.0, 1.0))

        if degrees:
            alpha = np.rad2deg(alpha)
            beta  = np.rad2deg(beta)
            ylabel = "Angle [deg]"
        else:
            ylabel = "Angle [rad]"

        plt.figure(figsize=(12, 5), facecolor="black")
        ax = plt.gca()
        ax.set_facecolor("black")

        ax.plot(t, alpha, color="#00FFFF", linewidth=2.5,
                label=r"$\alpha$ (AoA)")
        ax.plot(t, beta, color="#FFA500", linewidth=2.5,
                label=r"$\beta$ (Sideslip)")

        ax.set_xlabel("Time [s]", color="white")
        ax.set_ylabel(ylabel, color="white")
        ax.set_title("Angle of Attack and Sideslip vs Time",
                    color="white", pad=10)

        ax.tick_params(colors="white")
        ax.grid(True, color="gray", alpha=0.25)

        for spine in ax.spines.values():
            spine.set_color("white")

        ax.legend(
            facecolor="black",
            edgecolor="white",
            labelcolor="white"
        )

        plt.tight_layout()
        plt.show()



    def plot_body_accelerations(self):
        """
        Plot body-axis translational accelerations in g's
        using separate subplots for clarity.

        Frame:
        - Body axes
        - Units: g ()
        """

        if not self.results:
            print("No results to plot.")
            return

        r = self.results

        if not all(k in r for k in ("udot", "vdot", "wdot")):
            raise KeyError("Body accelerations not found in results.")

        t = r["time"]

        # Convert m/s² → g
        g0 = 9.80665
        ax_g = r["udot"] / g0
        ay_g = r["vdot"] / g0
        az_g = r["wdot"] / g0

        # -------------------------------------------------
        # Figure & subplots (dark theme)
        # -------------------------------------------------
        fig, axes = plt.subplots(
            3, 1,
            figsize=(12, 8),
            sharex=True
        )
        fig.patch.set_facecolor("black")

        colors = ["#00FFFF", "#FFA500", "#00FF7F"]
        labels = [
            "X-body (Axial)",
            "Y-body (Lateral)",
            "Z-body (Normal)"
        ]
        data = [ax_g, ay_g, az_g]

        for ax, y, color, label in zip(axes, data, colors, labels):
            ax.set_facecolor("black")

            ax.plot(t, y, color=color, linewidth=2.5)
            ax.set_ylabel("g", color="white")
            ax.set_title(label, color="white", pad=6)

            ax.tick_params(colors="white")
            ax.grid(True, color="gray", alpha=0.25)

            for spine in ax.spines.values():
                spine.set_color("white")

            # Auto-scale each axis independently
            span = np.nanmax(np.abs(y))
            ax.set_ylim(-1.2 * span, 1.2 * span)

        axes[-1].set_xlabel("Time [s]", color="white")

        fig.suptitle(
            "Body-Axis Accelerations",
            color="white",
            fontsize=14,
            y=0.96
        )

        plt.tight_layout()
        plt.show()
