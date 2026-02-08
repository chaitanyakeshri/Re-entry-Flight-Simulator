import numpy as np


class Parachute:
    """
    Quasi-Steady Parachute Model
    ============================

    Represents a mid-fidelity parachute suitable for descent-phase
    simulation of atmospheric entry vehicles.

    Features:
    ---------
    - Altitude-based deployment logic
    - Altitude-based release logic
    - Smooth inflation (first-order exponential)
    - Drag-only force model
    - Optional load limiting

    Modeling Assumptions:
    ---------------------
    - Parachute dynamics are quasi-steady (no canopy dynamics)
    - Drag force aligned opposite to relative velocity
    - No lift, no line elasticity, no mass contribution
    - Attachment point fixed in BODY frame

    Intended Use:
    -------------
    - Entry/descent simulation
    - Terminal descent and recovery analysis
    - Monte Carlo landing dispersion studies
    """

    def __init__(
        self,
        diameter,
        drag_coefficient,
        deployment_altitude,
        release_altitude,
        r_attach_body,
        open_time=0.3,
        min_deploy_speed=5.0,
        max_force=None
    ):
        """
        Initialize parachute parameters.

        Parameters
        ----------
        diameter : float
            Parachute reference diameter [m]
        drag_coefficient : float
            Parachute drag coefficient Cd [-]
        deployment_altitude : float
            Altitude at which parachute deploys [m]
        release_altitude : float
            Altitude at which parachute is released [m]
            (must be lower than deployment_altitude)
        r_attach_body : array-like (3,)
            Attachment point location in BODY frame [m]
        open_time : float, optional
            Inflation time constant [s]
        min_deploy_speed : float, optional
            Minimum speed required for drag generation [m/s]
        max_force : float or None, optional
            Maximum allowable drag force [N]
        """

        # Sanity check on altitude logic
        if release_altitude >= deployment_altitude:
            raise ValueError(
                "release_altitude must be lower than deployment_altitude"
            )

        # -------------------------------
        # Geometry & Aerodynamics
        # -------------------------------
        self.diameter = float(diameter)
        self.Cd = float(drag_coefficient)
        self.area = np.pi * (self.diameter / 2) ** 2

        # Deployment logic
        self.deployment_altitude = deployment_altitude
        self.release_altitude = release_altitude

        # Attachment point (BODY frame)
        self.r_attach = np.asarray(r_attach_body, dtype=float)
        if self.r_attach.shape != (3,):
            raise ValueError("r_attach_body must be a 3-element vector")

        # -------------------------------
        # Inflation & Limits
        # -------------------------------
        self.open_time = max(open_time, 1e-3)
        self.min_deploy_speed = min_deploy_speed
        self.max_force = max_force

        # -------------------------------
        # Internal State
        # -------------------------------
        self.deployed = False
        self.released = False
        self.deployment_time = None

    # -------------------------------------------------
    # DEPLOYMENT & RELEASE LOGIC (ALTITUDE-BASED)
    # -------------------------------------------------
    def update_state(self, altitude, time):
        """
        Update parachute deployment state based on altitude.

        Parameters
        ----------
        altitude : float
            Current altitude above sea level [m]
        time : float
            Simulation time [s]
        """

        # Already released → no further state changes
        if self.released:
            return

        # Deployment condition
        if not self.deployed and altitude <= self.deployment_altitude:
            self.deployed = True
            self.deployment_time = time
            return

        # Release condition
        if self.deployed and altitude <= self.release_altitude:
            self.deployed = False
            self.released = True

    def reset(self):
        """
        Reset parachute state for re-simulation or Monte Carlo runs.
        """
        self.deployed = False
        self.released = False
        self.deployment_time = None

    # -------------------------------------------------
    # INFLATION MODEL
    # -------------------------------------------------
    def inflation_factor(self, time):
        """
        Compute inflation factor τ ∈ [0, 1].

        Uses a first-order exponential inflation model:
            τ = 1 − exp(−Δt / open_time)
        """
        if not self.deployed or self.deployment_time is None:
            return 0.0

        dt = time - self.deployment_time
        if dt <= 0.0:
            return 0.0

        return 1.0 - np.exp(-dt / self.open_time)

    # -------------------------------------------------
    # DRAG FORCE (BODY FRAME)
    # -------------------------------------------------
    def get_drag_vector(self, velocity_body, air_density, time=None):
        """
        Compute parachute drag force vector in BODY frame.

        Parameters
        ----------
        velocity_body : ndarray (3,)
            Vehicle velocity relative to air in BODY frame [m/s]
        air_density : float
            Local atmospheric density [kg/m³]
        time : float
            Simulation time [s]

        Returns
        -------
        ndarray (3,)
            Drag force vector in BODY frame [N]
        """

        # Parachute inactive
        if not self.deployed or self.released or time is None:
            return np.zeros(3)

        V = np.linalg.norm(velocity_body)
        if V < self.min_deploy_speed:
            return np.zeros(3)

        # Inflation scaling
        tau = self.inflation_factor(time)

        # Dynamic pressure
        Q = 0.5 * air_density * V ** 2

        # Drag direction: opposite to velocity
        e_drag = -velocity_body / max(V, 1e-3)

        # Drag magnitude
        D = tau * Q * self.Cd * self.area

        # Optional load limiting
        if self.max_force is not None:
            D = min(D, self.max_force)

        return D * e_drag

    # -------------------------------------------------
    # DIAGNOSTICS & LOGGING
    # -------------------------------------------------
    def get_status(self):
        """
        Return parachute state and parameters for logging.
        """
        return {
            "deployed": self.deployed,
            "released": self.released,
            "deployment_altitude": self.deployment_altitude,
            "release_altitude": self.release_altitude,
            "deployment_time": self.deployment_time,
            "area": self.area,
            "Cd": self.Cd,
        }
