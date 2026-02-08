import numpy as np
import copy
import matplotlib.pyplot as plt
from solver_quat import quat_from_flight_path_angle
from solver_quat import SixDOFSimulator


"""
landing_ellipse.py
==================

Monte Carlo landing dispersion analysis and landing ellipse generation
for atmospheric entry vehicles.

This module:
- Runs repeated 6-DOF simulations with perturbed initial conditions
- Collects impact points in the horizontal (N–E) plane
- Computes covariance-based landing ellipses (1σ, 2σ, 3σ)
- Optionally visualizes impact cloud and dispersion ellipse

Statistical Interpretation:
---------------------------
- Dispersion is modeled as a 2D Gaussian in the horizontal plane
- Ellipse axes are derived from covariance eigenvalues
- 1σ ellipse encloses ~39% probability
- 3σ ellipse encloses ~99.7% probability (Gaussian assumption)

Coordinate Conventions:
-----------------------
- Impact points expressed in NED horizontal plane:
    x → North [m]
    y → East  [m]

Intended Use:
-------------
- Entry guidance robustness analysis
- Landing footprint estimation
- Monte Carlo validation of GNC performance
"""


def compute_landing_ellipse(
    capsule,
    environment,
    parachutes,
    X0_nominal,
    t_span,
    lat0_deg,
    lon0_deg,
    gamma,
    heading,
    N_mc=100,
    uncertainties=None,
    random_seed=1,
    plot=True
):
    """
    Perform Monte Carlo landing dispersion analysis and compute
    covariance-based landing ellipse.

    Parameters
    ----------
    capsule : Capsule
        Nominal capsule object (will be deep-copied internally)
    environment : Environment
        Atmospheric and gravity model
    parachutes : list
        List of parachute objects
    X0_nominal : array-like (13,)
        Nominal initial state vector
    t_span : list or tuple
        Integration time span [t0, tf]
    lat0_deg, lon0_deg : float
        Entry latitude and longitude (for reporting / consistency)
    N_mc : int, optional
        Number of Monte Carlo samples
    uncertainties : dict, optional
        1σ uncertainty definitions
    random_seed : int, optional
        Random seed for reproducibility
    plot : bool, optional
        Whether to generate impact cloud and ellipse plot

    Returns
    -------
    dict
        Structured results including impact points, covariance,
        and ellipse parameters
    """

    np.random.seed(random_seed)

    # ---------------------------------------------------------
    # DEFAULT UNCERTAINTY MODEL (PHYSICAL & CONSERVATIVE)
    # ---------------------------------------------------------
    if uncertainties is None:
        uncertainties = {

            # Entry state
            "V0": 10.0,              # Initial speed [m/s]
            "gamma": 0.02,           # Flight-path angle [deg]
            "heading": 0.01,         # Heading angle [deg]
            "bank": 5.0,             # Bank angle [deg]

            # Mass properties
            "mass_frac": 0.02,       # ±2%
            "cg_x": 0.005,           # CG uncertainty [m]
            "cg_y": 0.005,
            "cg_z": 0.003,
                                     ## CP Uncertanity 
            "cp_x": 0.005,   # m
            "cp_y": 0.003,
            "cp_z": 0.003,


            # Aerodynamics
            "CA0_frac": 0.05,        # Axial coefficient ±5%
            "CN_alpha_frac": 0.05,   # Normal slope ±5%
            "CY_beta_frac": 0.05,    # Side force slope ±5%
            "Cm_q_frac": 0.05,       # Pitch moment slope ±5%
            "Cn_r_frac": 0.05,       # Yaw moment slope ±5%

            # Parachutes
            "chute_cd_frac": 0.08,   # Drag coefficient ±8%
            "chute_area_frac": 0.05  # Diameter / area uncertainty ±5%
        }

    print("\n=== MONTE CARLO UNCERTAINTIES (1σ) ===")
    for k, v in uncertainties.items():
        print(f"{k:20s}: ±{v}")
    print("=" * 50)

    # ---------------------------------------------------------
    # NOMINAL ENTRY PARAMETERS
    # ---------------------------------------------------------
    u0, v0, w0 = X0_nominal[0:3]
    V0_nom = np.linalg.norm([u0, v0, w0])

    # Nominal flight-path definition (external source / notebook)
    gamma_nom = gamma     # deg
    heading_nom = heading  # deg

    impact_points = []

    # ---------------------------------------------------------
    # MONTE CARLO SIMULATION LOOP
    # ---------------------------------------------------------
    for i in range(N_mc):
        print("Iteration:", i, "out of", N_mc)

        # -------------------------------
        # Sample uncertainties
        # -------------------------------
        dV = np.random.normal(0.0, uncertainties["V0"])
        dgamma = np.random.normal(0.0, uncertainties["gamma"])
        dheading = np.random.normal(0.0, uncertainties["heading"])
        dbank = np.random.normal(0.0, uncertainties["bank"])

        # Deep-copy capsule to avoid cross-run contamination
        cap_i = copy.deepcopy(capsule)

        # -------------------------------
        # Mass variation
        # -------------------------------
        dmass = np.random.normal(0.0, uncertainties["mass_frac"])
        cap_i.mass *= (1.0 + dmass)

        # -------------------------------
        # CG offsets (BODY frame)
        # -------------------------------
        cap_i.r_cg = np.array([
            cap_i.r_cg[0] + np.random.normal(0.0, uncertainties["cg_x"]),
            cap_i.r_cg[1] + np.random.normal(0.0, uncertainties["cg_y"]),
            cap_i.r_cg[2] + np.random.normal(0.0, uncertainties["cg_z"]),
        ])

        #----------------------------------
        # CP offset (BODY Frame)
        # -------------------------------
        cap_i.r_cp = np.array([
            cap_i.r_cp[0] + np.random.normal(0.0, uncertainties["cp_x"]),
            cap_i.r_cp[1] + np.random.normal(0.0, uncertainties["cp_y"]),
            cap_i.r_cp[2] + np.random.normal(0.0, uncertainties["cp_z"]),
        ])

        # -------------------------------
        # Bank angle perturbation
        # -------------------------------
        cap_i.bank_angle += np.deg2rad(dbank)

        # -------------------------------
        # Aerodynamic coefficient perturbations
        # -------------------------------
        cap_i.CA0 *= (1.0 + np.random.normal(0.0, uncertainties["CA0_frac"]))
        cap_i.CN_alpha *= (1.0 + np.random.normal(0.0, uncertainties["CN_alpha_frac"]))
        cap_i.CY_beta *= (1.0 + np.random.normal(0.0, uncertainties["CY_beta_frac"]))
        cap_i.Cm_q *= (1.0 + np.random.normal(0.0, uncertainties["Cm_q_frac"]))
        cap_i.Cn_r *= (1.0 + np.random.normal(0.0, uncertainties["Cn_r_frac"]))

        # -------------------------------
        # Initial state perturbation
        # -------------------------------
        X_i = np.array(X0_nominal, dtype=float)

        # Velocity magnitude
        V_new = V0_nom + dV
        X_i[0:3] *= V_new / V0_nom

        # Attitude from flight-path definition
        X_i[6:10] = quat_from_flight_path_angle(
            gamma=gamma_nom + dgamma,
            heading=heading_nom + dheading
        )

        # -------------------------------
        # Parachute perturbations
        # -------------------------------
        chutes_i = []
        for chute in parachutes:
            c = copy.deepcopy(chute)
            c.Cd *= (1.0 + np.random.normal(0.0, uncertainties["chute_cd_frac"]))
            c.diameter *= (1.0 + np.random.normal(0.0, uncertainties["chute_area_frac"]))
            chutes_i.append(c)

        # -------------------------------
        # Run simulation
        # -------------------------------
        sim_i = SixDOFSimulator(cap_i, environment, chutes_i)
        sim_i.simulate(X_i, t_span)

        # Impact point (horizontal plane)
        x_imp = sim_i.results["x"][-1]
        y_imp = sim_i.results["y"][-1]
        impact_points.append([x_imp, y_imp])

    impact_points = np.array(impact_points)

    # ---------------------------------------------------------
    # STATISTICAL ANALYSIS
    # ---------------------------------------------------------
    mean_xy = impact_points.mean(axis=0)
    cov_xy = np.cov(impact_points.T)

    # Principal axes via eigen-decomposition
    eigvals, eigvecs = np.linalg.eigh(cov_xy)
    idx = eigvals.argsort()[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    sigma_major = np.sqrt(eigvals[0])
    sigma_minor = np.sqrt(eigvals[1])
    ellipse_angle = np.arctan2(eigvecs[1, 0], eigvecs[0, 0])

    # ---------------------------------------------------------
    # ELLIPSE PARAMETERS
    # ---------------------------------------------------------
    a_1 = sigma_major
    b_1 = sigma_minor

    a_3 = 3.0 * sigma_major
    b_3 = 3.0 * sigma_minor

    eccentricity = np.sqrt(1.0 - (b_1**2 / a_1**2))
    ellipse_angle_deg = np.rad2deg(ellipse_angle)

    area_3sigma = np.pi * a_3 * b_3 / 1e6  # km²

    # ---------------------------------------------------------
    # SUMMARY OUTPUT
    # ---------------------------------------------------------
    print("\n" + "=" * 52)
    print(" LANDING ELLIPSE PARAMETERS (HORIZONTAL PLANE)")
    print("=" * 52)
    print(f"{'Center North (mean)':30s}: {mean_xy[0]:10.1f} m")
    print(f"{'Center East (mean)':30s}: {mean_xy[1]:10.1f} m")
    print("-" * 52)
    print(f"{'1σ Major Axis':30s}: {a_1:10.1f} m")
    print(f"{'1σ Minor Axis':30s}: {b_1:10.1f} m")
    print(f"{'3σ Major Axis':30s}: {a_3:10.1f} m")
    print(f"{'3σ Minor Axis':30s}: {b_3:10.1f} m")
    print("-" * 52)
    print(f"{'Ellipse Eccentricity':30s}: {eccentricity:10.3f}")
    print(f"{'Orientation from North':30s}: {ellipse_angle_deg:10.2f} deg")
    print(f"{'3σ Area':30s}: {area_3sigma:10.2f} km²")
    print("=" * 52 + "\n")

    # ---------------------------------------------------------
    # OPTIONAL PLOTTING
    # ---------------------------------------------------------
    if plot:
        t = np.linspace(0, 2 * np.pi, 400)

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_facecolor("white")

        ax.scatter(
            impact_points[:, 0],
            impact_points[:, 1],
            s=20, alpha=0.4, label="Monte Carlo Impacts"
        )

        for k, ls in zip([1, 2, 3], ["-", "--", ":"]):
            a = k * sigma_major
            b = k * sigma_minor

            ellipse = np.vstack([a * np.cos(t), b * np.sin(t)])
            R = np.array([
                [np.cos(ellipse_angle), -np.sin(ellipse_angle)],
                [np.sin(ellipse_angle),  np.cos(ellipse_angle)],
            ])

            ellipse_xy = R @ ellipse + mean_xy[:, None]
            ax.plot(ellipse_xy[0], ellipse_xy[1],
                    linestyle=ls, linewidth=2, label=f"{k}σ Ellipse")

        ax.scatter(mean_xy[0], mean_xy[1],
                   color="red", s=80, label="Mean Impact")

        ax.set_xlabel("Downrange (North) [m]")
        ax.set_ylabel("Crossrange (East) [m]")
        ax.set_title("Landing Dispersion & Ellipse")
        ax.axis("equal")
        ax.grid(True)
        ax.legend()
        plt.tight_layout()
        plt.show()

    # ---------------------------------------------------------
    # RETURN STRUCTURED RESULTS
    # ---------------------------------------------------------
    return {
        "impact_points": impact_points,
        "mean": mean_xy,
        "covariance": cov_xy,
        "sigma_major": a_1,
        "sigma_minor": b_1,
        "sigma_major_3sigma": a_3,
        "sigma_minor_3sigma": b_3,
        "eccentricity": eccentricity,
        "ellipse_angle_rad": ellipse_angle,
        "ellipse_angle_deg": ellipse_angle_deg,
        "area_3sigma_km2": area_3sigma,
    }
