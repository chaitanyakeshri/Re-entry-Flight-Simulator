import numpy as np
import matplotlib.pyplot as plt


class Capsule:
    """
    Capsule Aerodynamic and Physical Model
    ======================================

    Represents a blunt-body atmospheric re-entry capsule with simplified
    aerodynamic force and moment modeling suitable for 6-DOF simulation.

    This class encapsulates:
    - Mass and inertia properties
    - Reference geometry
    - Aerodynamic coefficient models (Mach-dependent)
    - Aerodynamic force and moment computation in wind/body frames

    Coordinate Frames:
    ------------------
    - BODY frame:
        x → forward
        y → right
        z → down
    - WIND frame:
        x_w → along relative wind (drag positive)
        y_w → right
        z_w → down

    Assumptions:
    ------------
    - Rigid body
    - Low-order aerodynamic model (linear in α, β)
    - Suitable for conceptual design / guidance & control analysis
    - No aeroelastic or ablation effects modeled

    Intended Use:
    -------------
    - 6-DOF trajectory propagation
    - Entry dynamics, stability, and control analysis
    """

    def __init__(
        self,
        mass,
        d_ref,
        h_ref,
        moments_of_inertia,
        aero_coeffs,
        r_cp_body,
        r_cg_body,
        bank_angle
    ):
        """
        Initialize capsule physical and aerodynamic properties.

        Parameters
        ----------
        mass : float
            Capsule mass [kg]
        d_ref : float
            Reference diameter [m]
        h_ref : float
            Reference length (used for moment scaling) [m]
        moments_of_inertia : array-like (3,)
            Principal moments of inertia in BODY frame [kg·m²]
        aero_coeffs : dict
            Aerodynamic coefficient dictionary
        r_cp_body : array-like (3,)
            Center of pressure location in BODY frame [m]
        r_cg_body : array-like (3,)
            Center of gravity location in BODY frame [m]
        bank_angle : float
            Capsule bank angle [rad]
        """

        # -------------------------------
        # Mass & Geometry
        # -------------------------------
        self.mass = float(mass)
        self.d_ref = float(d_ref)
        self.h_ref = float(h_ref)
        self.I = np.asarray(moments_of_inertia, dtype=float)

        # Reference area (circular blunt body)
        self.S_ref = np.pi * (0.5 * self.d_ref) ** 2

        # -------------------------------
        # Aerodynamic Coefficients
        # -------------------------------
        # Static coefficients
        self.CA0 = aero_coeffs.get("CA0", 1.77)           # Axial (drag) coefficient
        self.CN_alpha = aero_coeffs.get("CN_alpha", 2.0) # Normal force slope
        self.CY_beta = aero_coeffs.get("CY_beta", 2.0)   # Side force slope

        # Dynamic derivatives
        self.Cm_q = aero_coeffs.get("Cm_q", -8.0)                 # Pitch damping
        self.Cn_r = aero_coeffs.get("Cn_r", -8.0)                 # Yaw damping
        self.Cm_alpha_dot = aero_coeffs.get("Cm_alpha_dot", -4.0) # Unsteady α
        self.Cn_beta_dot = aero_coeffs.get("Cn_beta_dot", -4.0)   # Unsteady β

        # -------------------------------
        # Geometry (BODY frame)
        # -------------------------------
        self.r_cp = np.asarray(r_cp_body, dtype=float)
        self.r_cg = np.asarray(r_cg_body, dtype=float)

        # Fixed bank angle (if used by guidance)
        self.bank_angle = bank_angle  # [rad]

    # ======================================================================
    # BLUNT-BODY AERODYNAMICS: FORCES & MOMENTS
    # ======================================================================
    def compute_aerodynamic_forces_and_moments(
        self,
        V_air_body,
        angular_rates,
        rho,
        Mach,
        C_WB
    ):
        """
        Compute aerodynamic forces and moments acting on the capsule.

        Parameters
        ----------
        V_air_body : ndarray (3,)
            Air-relative velocity vector in BODY frame [m/s]
        angular_rates : ndarray (3,)
            Body angular rates [p, q, r] in BODY frame [rad/s]
        rho : float
            Atmospheric density [kg/m³]
        Mach : float
            Mach number [-]
        C_WB : ndarray (3x3)
            Direction cosine matrix from WIND → BODY frame

        Returns
        -------
        F_wind : ndarray (3,)
            Aerodynamic force in WIND axes [N]
        M_body : ndarray (3,)
            Aerodynamic moment about CG in BODY axes [N·m]
        """

        # Decompose velocity and angular rates
        u, v, w = V_air_body
        p, q, r = angular_rates

        # Airspeed magnitude
        V = np.linalg.norm(V_air_body)

        # Low-speed cutoff to avoid singularities
        if V < 0.5:
            return np.zeros(3), np.zeros(3), 0.0

        # -------------------------------
        # Wind-relative angles
        # -------------------------------
        # Angle of attack (α): rotation about body Y-axis
        alpha = np.arctan2(w, -u)

        # Sideslip angle (β): lateral velocity component
        beta = np.arcsin(np.clip(v / V, -1.0, 1.0))

        # Dynamic pressure
        Q = 0.5 * rho * V ** 2

        # Reference geometry
        S = self.S_ref
        L = self.h_ref

        # --------------------------------------------------
        # Mach-dependent aerodynamic scaling
        # --------------------------------------------------
        if Mach < 0.8:
            # Subsonic regime
            CA = self.CA0
            CN_alpha = self.CN_alpha
            CY_beta = self.CY_beta

        elif Mach < 5.0:
            # Transonic–supersonic interpolation
            f = (Mach - 0.8) / (5.0 - 0.8)
            CA = self.CA0 * (1.0 + 0.2 * f)
            CN_alpha = self.CN_alpha * (1.0 - 0.3 * f)
            CY_beta = self.CY_beta * (1.0 - 0.3 * f)

        else:
            # Hypersonic regime
            CA = 1.2 * self.CA0
            CN_alpha = 0.5 * self.CN_alpha
            CY_beta = 0.5 * self.CY_beta

        # -------------------------------
        # Force coefficients (WIND frame)
        # -------------------------------
        CN = CN_alpha * alpha
        CY = CY_beta * beta

        # WIND axes definition:
        # Xw → along relative wind (drag positive)
        # Yw → right
        # Zw → down
        F_wind = Q * S * np.array([
            -CA,   # Drag
            CY,    # Side force
            -CN    # Normal force
        ])

        # -------------------------------
        # Static moment due to CP–CG offset
        # -------------------------------
        r_arm = self.r_cp - self.r_cg

        # Convert force to BODY frame for moment calculation
        F_body = C_WB @ F_wind

        # Moment from force acting at CP relative to CG
        M_static = np.cross(r_arm, F_body)

        # --------------------------------------------------
        # Mach-scaled dynamic damping
        # --------------------------------------------------
        if Mach < 5.0:
            damp_scale = 1.0
        else:
            # Hypersonic damping degradation
            damp_scale = 1.0 / Mach

        # Non-dimensional angular rates
        q_hat = q * L / (2.0 * V)
        r_hat = r * L / (2.0 * V)

        # Pitch and yaw rate damping moments
        M_q = Q * S * L * self.Cm_q * q_hat * damp_scale
        N_r = Q * S * L * self.Cn_r * r_hat * damp_scale

        # -------------------------------
        # Unsteady aerodynamic damping
        # -------------------------------
        # Approximated using body rates
        alpha_dot = q
        beta_dot = r

        M_alpha_dot = (
            Q * S * L * self.Cm_alpha_dot *
            (alpha_dot * L / (2.0 * V)) * damp_scale
        )

        N_beta_dot = (
            Q * S * L * self.Cn_beta_dot *
            (beta_dot * L / (2.0 * V)) * damp_scale
        )

        # -------------------------------
        # Total aerodynamic moment (BODY)
        # -------------------------------
        M_dynamic = np.array([
            0.0,
            M_q + M_alpha_dot,
            N_r + N_beta_dot
        ])

        M_body = M_dynamic + M_static

        return F_wind, M_body

    # ======================================================================
    # Utilities
    # ======================================================================
    def get_state_dict(self):
        """
        Return a dictionary of capsule properties for logging or debugging.
        """
        return {
            "mass": self.mass,
            "diameter_ref": self.d_ref,
            "length_ref": self.h_ref,
            "area_ref": self.S_ref,
            "inertia": self.I,
            "CA0": self.CA0,
            "CN_alpha": self.CN_alpha,
        }

    def MoI_calculator(self):
        """
        Return the capsule moment of inertia tensor.
        """
        return self.I
