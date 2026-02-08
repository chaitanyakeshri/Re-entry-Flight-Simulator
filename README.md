# 6-DOF Capsule Re-Entry Simulation Framework 

## Overview

This repository implements a **modular six-degree-of-freedom (6-DOF) atmospheric re-entry simulation** for blunt-body capsules using **quaternion-based attitude dynamics**.  
It is intended for **engineering analysis, academic research, and system-level studies**, not flight software.

The framework supports:
- Full rigid-body translational and rotational dynamics
- Wind-aware aerodynamics
- Parachute deployment and inflation modeling
- Aerothermal heating estimation
- Monte Carlo landing dispersion analysis
- Landing ellipse generation
- High-quality post-processing and visualization

---

## Core Features

- Quaternion-based attitude propagation (no Euler singularities)
- Body–wind–inertial frame-consistent aerodynamics
- Altitude-triggered parachute deployment and release
- First-order Earth curvature effects
- Sutton–Graves convective heating + radiative heating
- Monte Carlo uncertainty propagation
- 1σ / 2σ / 3σ landing ellipses
- Publication-quality plots (dark theme, Cartopy world maps)

---

## Coordinate Frames and Conventions

### Inertial Frame
- **NED (North–East–Down)**
  - +X → North  
  - +Y → East  
  - +Z → Down  

### Body Frame
- +X → Forward
- +Y → Right
- +Z → Down

### Wind Frame
- +Xw → Along relative wind (drag direction)
- +Yw → Side-force direction
- +Zw → Completes right-handed system

### Quaternion Convention
- Quaternions represent **BODY → INERTIAL** rotation
- Stored as `[q0, q1, q2, q3]`
- Normalized as required during propagation

---

## State Vector Definition

The simulator propagates a **13-state vector**:


---

## Repository Structure
Repository Structure

capsule.py
  - Capsule mass properties, geometry, and aerodynamic model

parachute.py
  - Parachute deployment, inflation, and drag model

environment.py
  - Atmospheric model, gravity, and wind definitions

solver_quat.py
  - Quaternion utilities, 6-DOF equations of motion, numerical integrator

plots.py
  - Post-processing and visualization utilities

landing_ellipse.py
  - Monte Carlo landing dispersion and ellipse generation

Simulator.ipynb
  - Main simulation notebook (entry point)

README.md
  - Project documentation


---

## Module Documentation

### `capsule.py`
Defines the **rigid-body capsule model**.

Responsibilities:
- Mass and inertia properties
- Reference geometry
- Aerodynamic coefficient storage
- Mach-dependent force and moment generation
- Static and dynamic stability effects

Key class:
- `Capsule`

---

### `parachute.py`
Defines a **mid-fidelity parachute model**.

Capabilities:
- Altitude-triggered deployment and release
- Smooth inflation dynamics
- Drag-only force model
- Body-frame attachment modeling
- Optional maximum force limiting

Key class:
- `Parachute`

---

### `environment.py`
Defines the **atmospheric and environmental models**.

Includes:
- 1976 ISA atmosphere (extended)
- Density, temperature, pressure, gravity
- Multiple wind models:
  - Constant wind
  - Power-law surface wind
  - Exponential decay wind
  - Table-based radiosonde wind

Key classes:
- `Environment`
- `WindModels`
- `TableWindModel`

---

### `solver_quat.py`
Core **6-DOF physics engine and numerical integrator**.

Contains:
- Quaternion and DCM utilities
- Frame transformation utilities
- Full translational and rotational equations of motion
- Parachute force and moment coupling
- Earth curvature correction
- RK45 integration with event-based ground termination

Key components:
- `dynamics_6dof(...)`
- `SixDOFSimulator`

---

### `plots.py`
Dedicated **post-processing and visualization module**.

Provides:
- Quaternion → Euler (ZYX) conversion
- Derived kinematic and attitude metrics
- Dark-theme, publication-quality plots
- Mach, heating, attitude, rates, trajectories

Key class:
- `SixDOFPlotter`

---

### `landing_ellipse.py`
Monte Carlo **landing dispersion and ellipse generation**.

Features:
- Randomized uncertainty sampling
- Full nonlinear trajectory propagation
- Impact point statistics
- Covariance-based ellipse construction
- 1σ / 2σ / 3σ ellipse parameters
- Quantitative landing metrics

Key function:
- `compute_landing_ellipse(...)`

---

### `Simulator.ipynb`
Top-level **user-facing simulation notebook**.

Purpose:
- Acts as a self-documented usage manual
- Defines environment, capsule, parachutes, and initial state
- Runs deterministic simulations
- Generates all plots
- Performs Monte Carlo landing dispersion analysis

This is the **recommended entry point** for users.

---

## Typical Workflow

1. Select atmospheric and wind model  
2. Define capsule geometry, mass, and aerodynamics  
3. Define parachute configuration  
4. Specify initial altitude, velocity, flight-path angle, and heading  
5. Run deterministic 6-DOF simulation  
6. Post-process results and generate plots  
7. (Optional) Run Monte Carlo landing dispersion  

---

## Numerical Methods

- Time integration: `scipy.integrate.solve_ivp`
- Integration method: Explicit Runge–Kutta (RK45)
- Event detection: Ground impact termination
- Attitude propagation: Quaternion kinematics

---

## Intended Use Cases

- Atmospheric entry vehicle concept studies
- Sensitivity and uncertainty analysis
- GNC prototyping (open-loop / future closed-loop)
- Academic projects and theses
- Technical portfolio and interview demonstrations

---

## Design Philosophy

- Physics-first clarity
- Explicit coordinate-frame handling
- No hidden or implicit state
- Readability over premature optimization
- Modular, extensible architecture

This is an **engineering analysis tool**, not flight software.

---

## Dependencies

- Python ≥ 3.9
- NumPy
- SciPy
- Matplotlib
- Cartopy (for world map ground tracks)

---

## Potential Extensions

- Closed-loop guidance and bank-angle control
- Thermal protection system ablation
- Multi-body separation events
- Advanced atmospheric models
- Real-time visualization hooks

---

## License

Provided for **educational and research use only**.  
No warranty or flight-readiness is implied.
