# -*- coding: utf-8 -*-
"""
Aircraft Climb Trajectory Optimization Model

Project created by Harris Adnan and Ilan Lipsky on April 10, 2026.
"""

#!pip install casadi numpy matplotlib

"""
Aircraft Climb Trajectory Optimization (SciPy-only fallback, no IPOPT)

Uses:
- numpy
- scipy.optimize.minimize with trust-constr
- matplotlib

State variables:
    x(t): horizontal position [m]
    h(t): altitude [m]
    V(t): airspeed [m/s]
    m(t): mass [kg]

Control variables:
    T(t): thrust [N]
    gamma(t): flight path angle [rad]

Goal:
    Minimize fuel consumption during climb while satisfying nonlinear dynamics
    and terminal constraints.

Notes:
- This is a direct-transcription NLP solved with SciPy.
- Units are SI.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, Bounds, NonlinearConstraint


# ============================================================
# 1. Problem / aircraft parameters
# ============================================================

g = 9.81                 # gravity [m/s^2]
rho0 = 1.225             # sea-level air density [kg/m^3]
H_scale = 8500.0         # exponential atmosphere scale height [m]

S = 30.0                 # wing reference area [m^2]
CD0 = 0.02               # zero-lift drag coefficient
k_induced = 0.045        # induced drag factor
m_ref = 7500.0           # reference mass for simple CL estimate [kg]

T_max = 45000.0          # max thrust [N]
Isp = 3000.0             # effective specific impulse [s]
fuel_coeff = 1.0 / (Isp * g)   # m_dot = -fuel_coeff * T

# Time horizon
t0 = 0.0
tf = 240.0               # final time [s]
N = 60                   # number of nodes
dt = (tf - t0) / (N - 1)
time_grid = np.linspace(t0, tf, N)

# Initial conditions
x_init = 0.0             # [m]
h_init = 0.0             # [m]
V_init = 80.0            # [m/s]
m_init = 8000.0          # [kg]

# Target terminal conditions
h_target = 3000.0        # [m]
V_target = 140.0         # [m/s]

# Path bounds
h_min, h_max = 0.0, 12000.0
V_min, V_max = 60.0, 220.0
m_min = 6500.0

# Control bounds
T_min, T_max_bound = 5000.0, T_max
gamma_min_deg, gamma_max_deg = -3.0, 15.0
gamma_min = np.deg2rad(gamma_min_deg)
gamma_max = np.deg2rad(gamma_max_deg)

# Optional target for final horizontal progress
x_target_min = 12000.0   # [m]


# ============================================================
# 2. Helper functions
# ============================================================

def air_density(h):
    """Simple exponential atmosphere."""
    return rho0 * np.exp(-h / H_scale)


def drag(V, h, m):
    """
    Simple drag model:
        D = 0.5*rho*V^2*S*(CD0 + k*CL^2)

    Approximate CL from quasi-level support:
        CL ≈ (2*m*g)/(rho*V^2*S)
    """
    rho = air_density(h)
    V_safe = np.maximum(V, 1.0)
    q = 0.5 * rho * V_safe**2
    CL = (2.0 * m * g) / np.maximum(rho * V_safe**2 * S, 1e-6)
    CD = CD0 + k_induced * CL**2
    return q * S * CD


def pack_decision_variables(x, h, V, m, T, gamma):
    """Flatten all variables into a single vector z."""
    return np.concatenate([x, h, V, m, T, gamma])


def unpack_decision_variables(z):
    """Recover each trajectory/control array from decision vector z."""
    idx = 0
    x = z[idx:idx+N]; idx += N
    h = z[idx:idx+N]; idx += N
    V = z[idx:idx+N]; idx += N
    m = z[idx:idx+N]; idx += N
    T = z[idx:idx+N]; idx += N
    gamma = z[idx:idx+N]; idx += N
    return x, h, V, m, T, gamma


# ============================================================
# 3. Objective function
# ============================================================

def objective(z):
    """
    Minimize fuel burn with mild regularization on controls.

    Primary term:
        fuel_used = m_init - m_final

    Regularization:
        penalize large changes in T and gamma to encourage smooth controls
    """
    x, h, V, m, T, gamma = unpack_decision_variables(z)

    fuel_used = m_init - m[-1]

    # Smoothness penalties
    dT = np.diff(T)
    dgamma = np.diff(gamma)

    smooth_T = 1e-8 * np.sum(dT**2)
    smooth_gamma = 1e1 * np.sum(dgamma**2)

    # Mild penalty to encourage reaching a meaningful forward distance
    progress_penalty = 1e-6 * max(0.0, x_target_min - x[-1])**2

    return fuel_used + smooth_T + smooth_gamma + progress_penalty


# ============================================================
# 4. Dynamic equality constraints
# ============================================================

def dynamics_constraints(z):
    """
    Enforce discretized dynamics using forward Euler:

        x_{k+1} = x_k + dt * V_k cos(gamma_k)
        h_{k+1} = h_k + dt * V_k sin(gamma_k)
        V_{k+1} = V_k + dt * (T_k - D_k)/m_k - g*sin(gamma_k)
        m_{k+1} = m_k - dt * fuel_coeff*T_k

    Also enforce initial and terminal conditions.
    """
    x, h, V, m, T, gamma = unpack_decision_variables(z)

    cons = []

    # Initial conditions
    cons.append(x[0] - x_init)
    cons.append(h[0] - h_init)
    cons.append(V[0] - V_init)
    cons.append(m[0] - m_init)

    # Dynamics at each interval
    for k in range(N - 1):
        Dk = drag(V[k], h[k], m[k])

        x_next_pred = x[k] + dt * V[k] * np.cos(gamma[k])
        h_next_pred = h[k] + dt * V[k] * np.sin(gamma[k])
        V_next_pred = V[k] + dt * ((T[k] - Dk) / m[k] - g * np.sin(gamma[k]))
        m_next_pred = m[k] - dt * fuel_coeff * T[k]

        cons.append(x[k + 1] - x_next_pred)
        cons.append(h[k + 1] - h_next_pred)
        cons.append(V[k + 1] - V_next_pred)
        cons.append(m[k + 1] - m_next_pred)

    # Terminal conditions
    cons.append(h[-1] - h_target)
    cons.append(V[-1] - V_target)

    return np.array(cons)


# ============================================================
# 5. Inequality / path constraints
# ============================================================

def path_constraints(z):
    """
    Return vector c(z) for inequality bounds lb <= c(z) <= ub.

    We include:
    - altitude h
    - speed V
    - mass m
    - final horizontal progress x_final
    """
    x, h, V, m, T, gamma = unpack_decision_variables(z)

    c = np.concatenate([
        h,                  # bounded by [h_min, h_max]
        V,                  # bounded by [V_min, V_max]
        m,                  # bounded by [m_min, inf]
        np.array([x[-1]])   # bounded by [x_target_min, inf]
    ])
    return c


# ============================================================
# 6. Initial guess
# ============================================================

def build_initial_guess():
    """
    Construct a feasible-ish initial guess.
    It does not need to satisfy constraints exactly, but it should be reasonable.
    """
    x_guess = np.linspace(x_init, 15000.0, N)
    h_guess = np.linspace(h_init, h_target, N)
    V_guess = np.linspace(V_init, V_target, N)
    m_guess = np.linspace(m_init, 7600.0, N)
    T_guess = np.full(N, 0.65 * T_max)
    gamma_guess = np.full(N, np.deg2rad(5.0))

    return pack_decision_variables(
        x_guess, h_guess, V_guess, m_guess, T_guess, gamma_guess
    )


# ============================================================
# 7. Bounds on decision variables
# ============================================================

def build_variable_bounds():
    """
    Variable-wise bounds for all decision variables.
    """
    x_lb = np.full(N, 0.0)
    x_ub = np.full(N, 1.0e6)

    h_lb_arr = np.full(N, h_min)
    h_ub_arr = np.full(N, h_max)

    V_lb_arr = np.full(N, V_min)
    V_ub_arr = np.full(N, V_max)

    m_lb_arr = np.full(N, m_min)
    m_ub_arr = np.full(N, m_init)

    T_lb_arr = np.full(N, T_min)
    T_ub_arr = np.full(N, T_max_bound)

    gamma_lb_arr = np.full(N, gamma_min)
    gamma_ub_arr = np.full(N, gamma_max)

    lb = np.concatenate([
        x_lb, h_lb_arr, V_lb_arr, m_lb_arr, T_lb_arr, gamma_lb_arr
    ])

    ub = np.concatenate([
        x_ub, h_ub_arr, V_ub_arr, m_ub_arr, T_ub_arr, gamma_ub_arr
    ])

    return Bounds(lb, ub)


# ============================================================
# 8. Solve optimization problem
# ============================================================

def solve_problem():
    z0 = build_initial_guess()
    bounds = build_variable_bounds()

    # Equality constraints: dynamics + initial/final conditions
    dyn0 = dynamics_constraints(z0)
    eq_constraint = NonlinearConstraint(
        dynamics_constraints,
        lb=np.zeros_like(dyn0),
        ub=np.zeros_like(dyn0)
    )

    # Path constraints:
    # h in [h_min, h_max], V in [V_min, V_max], m in [m_min, inf], x_final >= x_target_min
    pc0 = path_constraints(z0)

    lb_path = np.concatenate([
        np.full(N, h_min),
        np.full(N, V_min),
        np.full(N, m_min),
        np.array([x_target_min])
    ])

    ub_path = np.concatenate([
        np.full(N, h_max),
        np.full(N, V_max),
        np.full(N, np.inf),
        np.array([np.inf])
    ])

    path_constraint = NonlinearConstraint(
        path_constraints,
        lb=lb_path,
        ub=ub_path
    )

    result = minimize(
        objective,
        z0,
        method="trust-constr",
        bounds=bounds,
        constraints=[eq_constraint, path_constraint],
        options={
            "maxiter": 500,
            "verbose": 3
        }
    )

    return result


# ============================================================
# 9. Post-processing and plotting
# ============================================================

def plot_results(z_opt):
    x, h, V, m, T, gamma = unpack_decision_variables(z_opt)

    fuel_used = m_init - m[-1]

    print("\nOptimization summary")
    print("-" * 40)
    print(f"Final horizontal distance : {x[-1]:.2f} m")
    print(f"Final altitude            : {h[-1]:.2f} m")
    print(f"Final speed               : {V[-1]:.2f} m/s")
    print(f"Final mass                : {m[-1]:.2f} kg")
    print(f"Fuel used                 : {fuel_used:.2f} kg")
    print(f"Average thrust            : {np.mean(T):.2f} N")
    print(f"Average gamma             : {np.rad2deg(np.mean(gamma)):.2f} deg")

    # ============================================================
    # Single Figure with Subplots
    # ============================================================

    fig, axs = plt.subplots(3, 2, figsize=(12, 10))

    # 1. Trajectory (x vs h)
    axs[0, 0].plot(x / 1000.0, h / 1000.0)
    axs[0, 0].set_title("Climb Trajectory")
    axs[0, 0].set_xlabel("Distance [km]")
    axs[0, 0].set_ylabel("Altitude [km]")
    axs[0, 0].grid(True)

    # 2. Velocity
    axs[0, 1].plot(time_grid, V)
    axs[0, 1].set_title("Velocity Profile")
    axs[0, 1].set_xlabel("Time [s]")
    axs[0, 1].set_ylabel("Velocity [m/s]")
    axs[0, 1].grid(True)

    # 3. Thrust
    axs[1, 0].plot(time_grid, T)
    axs[1, 0].set_title("Thrust Profile")
    axs[1, 0].set_xlabel("Time [s]")
    axs[1, 0].set_ylabel("Thrust [N]")
    axs[1, 0].grid(True)

    # 4. Flight Path Angle
    axs[1, 1].plot(time_grid, np.rad2deg(gamma))
    axs[1, 1].set_title("Flight Path Angle")
    axs[1, 1].set_xlabel("Time [s]")
    axs[1, 1].set_ylabel("Gamma [deg]")
    axs[1, 1].grid(True)

    # 5. Mass
    axs[2, 0].plot(time_grid, m)
    axs[2, 0].set_title("Mass Depletion")
    axs[2, 0].set_xlabel("Time [s]")
    axs[2, 0].set_ylabel("Mass [kg]")
    axs[2, 0].grid(True)

    # 6. Hide unused subplot (bottom-right)
    axs[2, 1].axis("off")

    # Improve spacing
    plt.tight_layout()

    # Single window output
    plt.show()


# ============================================================
# 10. Main
# ============================================================

if __name__ == "__main__":
    result = solve_problem()

    print("\nSolver status:", result.message)
    print("Success:", result.success)
    print("Objective value:", result.fun)

    if result.success:
        plot_results(result.x)
    else:
        print("\nThe solver did not fully converge.")
        print("You can still inspect the best iterate returned so far.")
        plot_results(result.x)


# ============================================================

"""
Aircraft Climb Trajectory Optimization (CasADi + IPOPT)
Method: Direct Collocation (Trapezoidal Rule)

State variables:
    x(t): horizontal position [m]
    h(t): altitude [m]
    V(t): airspeed [m/s]
    m(t): mass [kg]

Control variables:
    T(t): thrust [N]
    gamma(t): flight path angle [rad]
"""

import casadi as ca
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1. Problem / Aircraft Parameters
# ============================================================
g = 9.81                 # gravity [m/s^2]
rho0 = 1.225             # sea-level air density [kg/m^3]
H_scale = 8500.0         # exponential atmosphere scale height [m]

S = 30.0                 # wing reference area [m^2]
CD0 = 0.02               # zero-lift drag coefficient
k_induced = 0.045        # induced drag factor

T_max_val = 45000.0      # max thrust [N]
Isp = 3000.0             # effective specific impulse [s]
fuel_coeff = 1.0 / (Isp * g) # c: fuel consumption coefficient

# Time horizon & Discretization
t0 = 0.0
tf = 240.0               # final time [s]
N = 60                   # number of nodes
dt = (tf - t0) / (N - 1)
time_grid = np.linspace(t0, tf, N)

# Initial conditions (Runway)
x_init = 0.0             # [m]
h_init = 0.0             # [m]
V_init = 80.0            # [m/s]
m_init = 8000.0          # [kg]

# Target terminal conditions
h_target = 3000.0        # [m]
V_target = 140.0         # [m/s]

# Bounds
h_max = 12000.0
V_min, V_max = 60.0, 220.0
m_min = 6500.0
T_min = 5000.0
gamma_min, gamma_max = np.deg2rad(-3.0), np.deg2rad(15.0)

# ============================================================
# 2. Setup CasADi NLP Framework
# ============================================================
opti = ca.Opti()

# --- Decision Variables ---
# States: 4 variables over N nodes
X = opti.variable(4, N)
x = X[0, :]
h = X[1, :]
V = X[2, :]
m = X[3, :]

# Controls: 2 variables over N nodes
U = opti.variable(2, N)
T = U[0, :]
gamma = U[1, :]

# ============================================================
# 3. Continuous Dynamics Helper Function
# ============================================================
def get_dynamics(state, control):
    """
    Returns dx/dt = f(x, u) based on the governing ODEs.
    """
    x_s, h_s, V_s, m_s = state[0], state[1], state[2], state[3]
    T_c, gamma_c = control[0], control[1]

    # Aerodynamics
    rho = rho0 * ca.exp(-h_s / H_scale)
    # Use a small smoothing factor for V to avoid division by zero during NLP init
    V_safe = ca.fmax(V_s, 1.0)
    q = 0.5 * rho * V_safe**2

    CL = (2.0 * m_s * g) / (rho * V_safe**2 * S + 1e-6)
    CD = CD0 + k_induced * CL**2
    D = q * S * CD

    # ODEs
    x_dot = V_s * ca.cos(gamma_c)
    h_dot = V_s * ca.sin(gamma_c)
    V_dot = (T_c - D) / m_s - g * ca.sin(gamma_c)
    m_dot = -fuel_coeff * T_c

    return ca.vertcat(x_dot, h_dot, V_dot, m_dot)

# ============================================================
# 4. Enforce Constraints
# ============================================================

# A. Initial Conditions
opti.subject_to(x[0] == x_init)
opti.subject_to(h[0] == h_init)
opti.subject_to(V[0] == V_init)
opti.subject_to(m[0] == m_init)

# B. Terminal Conditions
opti.subject_to(h[-1] == h_target)
opti.subject_to(V[-1] == V_target)

# C. Direct Collocation (Trapezoidal Rule)
# This implements the polynomial state approximation for the ODEs
for k in range(N - 1):
    state_k = X[:, k]
    control_k = U[:, k]
    state_next = X[:, k+1]
    control_next = U[:, k+1]

    f_k = get_dynamics(state_k, control_k)
    f_next = get_dynamics(state_next, control_next)

    # Trapezoidal integration constraint
    opti.subject_to(state_next == state_k + (dt / 2.0) * (f_k + f_next))

# D. Path Constraints (Operational bounds)
opti.subject_to(opti.bounded(0.0, h, h_max))
opti.subject_to(opti.bounded(V_min, V, V_max))
opti.subject_to(opti.bounded(m_min, m, m_init))
opti.subject_to(opti.bounded(T_min, T, T_max_val))
opti.subject_to(opti.bounded(gamma_min, gamma, gamma_max))

# ============================================================
# 5. Objective Function
# ============================================================
# Maximize final mass (equivalent to minimizing fuel consumption)
# We add a tiny regularization term to smooth the controls
smoothness_penalty = 1e-6 * ca.sumsqr(ca.diff(T)) + 1e-3 * ca.sumsqr(ca.diff(gamma))
opti.minimize(-m[-1] + smoothness_penalty)

# ============================================================
# 6. Initial Guess (Crucial for NLP stability)
# ============================================================
opti.set_initial(x, np.linspace(x_init, 15000.0, N))
opti.set_initial(h, np.linspace(h_init, h_target, N))
opti.set_initial(V, np.linspace(V_init, V_target, N))
opti.set_initial(m, np.linspace(m_init, 7600.0, N))
opti.set_initial(T, np.full(N, 0.65 * T_max_val))
opti.set_initial(gamma, np.full(N, np.deg2rad(5.0)))

# ============================================================
# 7. Solve using IPOPT
# ============================================================
p_opts = {"expand": True} # Expands CasADi graph for faster solving
s_opts = {"max_iter": 500, "tol": 1e-6, "print_level": 5}
opti.solver('ipopt', p_opts, s_opts)

try:
    sol = opti.solve()
    print("\n--- Optimization Successful! ---")

    # Extract optimal trajectories
    x_opt = sol.value(x)
    h_opt = sol.value(h)
    V_opt = sol.value(V)
    m_opt = sol.value(m)
    T_opt = sol.value(T)
    gamma_opt = sol.value(gamma)

except RuntimeError:
    print("\n--- Optimization Failed. Returning best current guess ---")
    x_opt = opti.debug.value(x)
    h_opt = opti.debug.value(h)
    V_opt = opti.debug.value(V)
    m_opt = opti.debug.value(m)
    T_opt = opti.debug.value(T)
    gamma_opt = opti.debug.value(gamma)

# ============================================================
# 8. Post-Processing & Visualization
# ============================================================
fuel_used = m_init - m_opt[-1]

print(f"Final horizontal distance : {x_opt[-1]/1000:.2f} km")
print(f"Final altitude            : {h_opt[-1]:.2f} m")
print(f"Final speed               : {V_opt[-1]:.2f} m/s")
print(f"Fuel used                 : {fuel_used:.2f} kg")

fig, axs = plt.subplots(3, 2, figsize=(12, 10))

axs[0, 0].plot(x_opt / 1000.0, h_opt)
axs[0, 0].set_title("Climb Trajectory")
axs[0, 0].set_xlabel("Distance [km]")
axs[0, 0].set_ylabel("Altitude [m]")
axs[0, 0].grid(True)

axs[0, 1].plot(time_grid, V_opt)
axs[0, 1].set_title("Velocity Profile")
axs[0, 1].set_xlabel("Time [s]")
axs[0, 1].set_ylabel("Velocity [m/s]")
axs[0, 1].grid(True)

axs[1, 0].plot(time_grid, T_opt)
axs[1, 0].set_title("Thrust Profile")
axs[1, 0].set_xlabel("Time [s]")
axs[1, 0].set_ylabel("Thrust [N]")
axs[1, 0].grid(True)

axs[1, 1].plot(time_grid, np.rad2deg(gamma_opt))
axs[1, 1].set_title("Flight Path Angle")
axs[1, 1].set_xlabel("Time [s]")
axs[1, 1].set_ylabel("Gamma [deg]")
axs[1, 1].grid(True)

axs[2, 0].plot(time_grid, m_opt)
axs[2, 0].set_title("Aircraft Mass")
axs[2, 0].set_xlabel("Time [s]")
axs[2, 0].set_ylabel("Mass [kg]")
axs[2, 0].grid(True)

axs[2, 1].axis("off")

plt.tight_layout()
plt.show()


# ============================================================


"""
Aircraft Climb Trajectory: Single Shooting Method
Method: Boundary Value Problem (BVP) Root Finding via Newton's Method

State variables:
    x(t): horizontal position [m]
    h(t): altitude [m]
    V(t): airspeed [m/s]
    m(t): mass [kg]

Control variables (Parameterized as constants for the BVP):
    T: constant thrust [N]
    gamma: constant flight path angle [rad]
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import root

# ============================================================
# 1. Problem / Aircraft Parameters
# ============================================================
g = 9.81
rho0 = 1.225
H_scale = 8500.0
S = 30.0
CD0 = 0.02
k_induced = 0.045

Isp = 3000.0
fuel_coeff = 1.0 / (Isp * g)

# Time horizon
t0, tf = 0.0, 240.0

# Initial conditions (Runway)
state_init = [0.0, 0.0, 80.0, 8000.0] # [x, h, V, m]

# Target terminal conditions
h_target = 3000.0
V_target = 140.0

# ============================================================
# 2. Continuous Dynamics (The Forward Model)
# ============================================================
def aircraft_dynamics(t, state, T, gamma):
    """
    ODEs for the aircraft. Used by the IVP integrator.
    """
    x, h, V, m = state

    # Aerodynamics
    rho = rho0 * np.exp(-h / H_scale)
    V_safe = max(V, 1.0)
    q = 0.5 * rho * V_safe**2

    CL = (2.0 * m * g) / (rho * V_safe**2 * S + 1e-6)
    CD = CD0 + k_induced * CL**2
    D = q * S * CD

    # State derivatives
    x_dot = V * np.cos(gamma)
    h_dot = V * np.sin(gamma)
    V_dot = (T - D) / m - g * np.sin(gamma)
    m_dot = -fuel_coeff * T

    return [x_dot, h_dot, V_dot, m_dot]

def ground_collision(t, state, T, gamma):
    """Event to stop integration if the aircraft crashes (h < 0)"""
    return state[1] - (-10.0) # Stop if it drops 10m below start
ground_collision.terminal = True

# ============================================================
# 3. The "Shooting" Function
# ============================================================
def shoot(controls):
    """
    Takes a guess for [Thrust, Gamma], integrates the ODEs to tf,
    and returns the error between the final state and the target state.
    """
    T_guess, gamma_guess = controls

    # Integrate forward in time
    sol = solve_ivp(
        fun=aircraft_dynamics,
        t_span=(t0, tf),
        y0=state_init,
        args=(T_guess, gamma_guess),
        events=ground_collision,
        dense_output=True,
        rtol=1e-6, atol=1e-8
    )

    # Get final state
    x_f, h_f, V_f, m_f = sol.y[:, -1]

    # Calculate boundary errors
    error_h = h_f - h_target
    error_V = V_f - V_target

    return [error_h, error_V]

# ============================================================
# 4. Solve the Boundary Value Problem
# ============================================================
if __name__ == "__main__":
    print("--- Starting Single Shooting Solver ---")

    # --------------------------------------------------------
    # SENSITIVITY DEMONSTRATION
    # --------------------------------------------------------
    initial_guess = [16000.0, np.deg2rad(5.0)] # [Thrust in N, Gamma in rad]

    print(f"Initial Guess -> Thrust: {initial_guess[0]} N, Gamma: {np.rad2deg(initial_guess[1]):.2f} deg")

    # Use Newton's method (via root) to find controls that zero out the errors
    result = root(shoot, initial_guess, method='hybr')

    if result.success:
        T_opt, gamma_opt = result.x
        print("\n--- Root Found! ---")
        print(f"Required Constant Thrust : {T_opt:.2f} N")
        print(f"Required Constant Gamma  : {np.rad2deg(gamma_opt):.2f} deg")

        # Integrate one last time to get the full trajectory for plotting
        sol_final = solve_ivp(
            fun=aircraft_dynamics,
            t_span=(t0, tf),
            y0=state_init,
            args=(T_opt, gamma_opt),
            t_eval=np.linspace(t0, tf, 100)
        )

        # Plotting
        t_plot = sol_final.t
        x_plot, h_plot, V_plot, m_plot = sol_final.y

        fig, axs = plt.subplots(2, 2, figsize=(10, 8))
        fig.suptitle("Shooting Method Results (Constant Controls)")

        axs[0, 0].plot(x_plot/1000, h_plot, color='red')
        axs[0, 0].set_title("Climb Trajectory")
        axs[0, 0].set_xlabel("Distance [km]")
        axs[0, 0].set_ylabel("Altitude [m]")
        axs[0, 0].grid(True)

        axs[0, 1].plot(t_plot, V_plot, color='red')
        axs[0, 1].set_title("Velocity Profile")
        axs[0, 1].set_xlabel("Time [s]")
        axs[0, 1].set_ylabel("Velocity [m/s]")
        axs[0, 1].grid(True)

        axs[1, 0].plot(t_plot, m_plot, color='red')
        axs[1, 0].set_title("Aircraft Mass")
        axs[1, 0].set_xlabel("Time [s]")
        axs[1, 0].set_ylabel("Mass [kg]")
        axs[1, 0].grid(True)

        # Plot the constant controls as horizontal lines
        axs[1, 1].axhline(T_opt, color='blue', label='Thrust [N]')
        axs[1, 1].axhline(np.rad2deg(gamma_opt)*1000, color='orange', label='Gamma [deg x 1000]')
        axs[1, 1].set_title("Controls (Constant)")
        axs[1, 1].legend()
        axs[1, 1].grid(True)

        plt.tight_layout()
        plt.show()

        fuel_used = state_init[3] - m_plot[-1]
        print(f"\nFuel Used (Shooting): {fuel_used:.2f} kg")

    else:
        print("\n--- Solver Failed ---")
        print(result.message)
        print("This highlights the 'Sensitivity to Initial Guess' mentioned in the proposal!")

"""
SOLVER CRASH EXAMPLE
Code is the same as above code block, but showcases model sensitivity to initial guess when changing
this guess to [5000.0, np.deg2rad(-15.0)], as the Newton solver will fail entirely.
 """

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import root

# ============================================================
# 1. Problem / Aircraft Parameters
# ============================================================
g = 9.81
rho0 = 1.225
H_scale = 8500.0
S = 30.0
CD0 = 0.02
k_induced = 0.045

Isp = 3000.0
fuel_coeff = 1.0 / (Isp * g)

# Time horizon
t0, tf = 0.0, 240.0

# Initial conditions (Runway)
state_init = [0.0, 0.0, 80.0, 8000.0] # [x, h, V, m]

# Target terminal conditions
h_target = 3000.0
V_target = 140.0

# ============================================================
# 2. Continuous Dynamics (The Forward Model)
# ============================================================
def aircraft_dynamics(t, state, T, gamma):
    """
    ODEs for the aircraft. Used by the IVP integrator.
    """
    x, h, V, m = state

    # Aerodynamics
    rho = rho0 * np.exp(-h / H_scale)
    V_safe = max(V, 1.0)
    q = 0.5 * rho * V_safe**2

    CL = (2.0 * m * g) / (rho * V_safe**2 * S + 1e-6)
    CD = CD0 + k_induced * CL**2
    D = q * S * CD

    # State derivatives
    x_dot = V * np.cos(gamma)
    h_dot = V * np.sin(gamma)
    V_dot = (T - D) / m - g * np.sin(gamma)
    m_dot = -fuel_coeff * T

    return [x_dot, h_dot, V_dot, m_dot]

def ground_collision(t, state, T, gamma):
    """Event to stop integration if the aircraft crashes (h < 0)"""
    return state[1] - (-10.0) # Stop if it drops 10m below start
ground_collision.terminal = True

# ============================================================
# 3. The "Shooting" Function
# ============================================================
def shoot(controls):
    """
    Takes a guess for [Thrust, Gamma], integrates the ODEs to tf,
    and returns the error between the final state and the target state.
    """
    T_guess, gamma_guess = controls

    # Integrate forward in time
    sol = solve_ivp(
        fun=aircraft_dynamics,
        t_span=(t0, tf),
        y0=state_init,
        args=(T_guess, gamma_guess),
        events=ground_collision,
        dense_output=True,
        rtol=1e-6, atol=1e-8
    )

    # Get final state
    x_f, h_f, V_f, m_f = sol.y[:, -1]

    # Calculate boundary errors
    error_h = h_f - h_target
    error_V = V_f - V_target

    return [error_h, error_V]

# ============================================================
# 4. Solve the Boundary Value Problem
# ============================================================
if __name__ == "__main__":
    print("--- Starting Single Shooting Solver ---")

    # --------------------------------------------------------
    # SENSITIVITY DEMONSTRATION
    # --------------------------------------------------------
    initial_guess = [5000.0, np.deg2rad(-15.0)] # [Thrust in N, Gamma in rad]

    print(f"Initial Guess -> Thrust: {initial_guess[0]} N, Gamma: {np.rad2deg(initial_guess[1]):.2f} deg")

    # Use Newton's method (via root) to find controls that zero out the errors
    result = root(shoot, initial_guess, method='hybr')

    if result.success:
        T_opt, gamma_opt = result.x
        print("\n--- Root Found! ---")
        print(f"Required Constant Thrust : {T_opt:.2f} N")
        print(f"Required Constant Gamma  : {np.rad2deg(gamma_opt):.2f} deg")

        # Integrate one last time to get the full trajectory for plotting
        sol_final = solve_ivp(
            fun=aircraft_dynamics,
            t_span=(t0, tf),
            y0=state_init,
            args=(T_opt, gamma_opt),
            t_eval=np.linspace(t0, tf, 100)
        )

        # Plotting
        t_plot = sol_final.t
        x_plot, h_plot, V_plot, m_plot = sol_final.y

        fig, axs = plt.subplots(2, 2, figsize=(10, 8))
        fig.suptitle("Shooting Method Results (Constant Controls)")

        axs[0, 0].plot(x_plot/1000, h_plot, color='red')
        axs[0, 0].set_title("Climb Trajectory")
        axs[0, 0].set_xlabel("Distance [km]")
        axs[0, 0].set_ylabel("Altitude [m]")
        axs[0, 0].grid(True)

        axs[0, 1].plot(t_plot, V_plot, color='red')
        axs[0, 1].set_title("Velocity Profile")
        axs[0, 1].set_xlabel("Time [s]")
        axs[0, 1].set_ylabel("Velocity [m/s]")
        axs[0, 1].grid(True)

        axs[1, 0].plot(t_plot, m_plot, color='red')
        axs[1, 0].set_title("Aircraft Mass")
        axs[1, 0].set_xlabel("Time [s]")
        axs[1, 0].set_ylabel("Mass [kg]")
        axs[1, 0].grid(True)

        # Plot the constant controls as horizontal lines
        axs[1, 1].axhline(T_opt, color='blue', label='Thrust [N]')
        axs[1, 1].axhline(np.rad2deg(gamma_opt)*1000, color='orange', label='Gamma [deg x 1000]')
        axs[1, 1].set_title("Controls (Constant)")
        axs[1, 1].legend()
        axs[1, 1].grid(True)

        plt.tight_layout()
        plt.show()

        fuel_used = state_init[3] - m_plot[-1]
        print(f"\nFuel Used (Shooting): {fuel_used:.2f} kg")

    else:
        print("\n--- Solver Failed ---")
        print(result.message)
        print("This highlights the 'Sensitivity to Initial Guess' mentioned in the proposal!")



# ============================================================


"""
Aircraft Climb Trajectory: Convergence Analysis / Mesh Refinement
Method: Direct Collocation (CasADi + IPOPT) looped over varying N
"""

import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
import time

# ============================================================
# 1. Problem / Aircraft Parameters (Constant across all N)
# ============================================================
g = 9.81
rho0 = 1.225
H_scale = 8500.0
S = 30.0
CD0 = 0.02
k_induced = 0.045
T_max_val = 45000.0
Isp = 3000.0
fuel_coeff = 1.0 / (Isp * g)

t0, tf = 0.0, 240.0

state_init = [0.0, 0.0, 80.0, 8000.0] # [x, h, V, m]
h_target = 3000.0
V_target = 140.0

h_max = 12000.0
V_min, V_max = 60.0, 220.0
m_min = 6500.0
T_min = 5000.0
gamma_min, gamma_max = np.deg2rad(-3.0), np.deg2rad(15.0)

# ============================================================
# 2. Encapsulated CasADi Solver Function
# ============================================================
def solve_collocation(N):
    """
    Builds and solves the Direct Collocation NLP for a given number of nodes N.
    Returns: (fuel_used, solve_time_seconds)
    """
    dt = (tf - t0) / (N - 1)

    opti = ca.Opti()

    X = opti.variable(4, N)
    x, h, V, m = X[0, :], X[1, :], X[2, :], X[3, :]

    U = opti.variable(2, N)
    T, gamma = U[0, :], U[1, :]

    def get_dynamics(state, control):
        x_s, h_s, V_s, m_s = state[0], state[1], state[2], state[3]
        T_c, gamma_c = control[0], control[1]

        rho = rho0 * ca.exp(-h_s / H_scale)
        V_safe = ca.fmax(V_s, 1.0)
        q = 0.5 * rho * V_safe**2

        CL = (2.0 * m_s * g) / (rho * V_safe**2 * S + 1e-6)
        CD = CD0 + k_induced * CL**2
        D = q * S * CD

        x_dot = V_s * ca.cos(gamma_c)
        h_dot = V_s * ca.sin(gamma_c)
        V_dot = (T_c - D) / m_s - g * ca.sin(gamma_c)
        m_dot = -fuel_coeff * T_c

        return ca.vertcat(x_dot, h_dot, V_dot, m_dot)

    # Constraints
    opti.subject_to(x[0] == state_init[0])
    opti.subject_to(h[0] == state_init[1])
    opti.subject_to(V[0] == state_init[2])
    opti.subject_to(m[0] == state_init[3])

    opti.subject_to(h[-1] == h_target)
    opti.subject_to(V[-1] == V_target)

    # Trapezoidal Collocation
    for k in range(N - 1):
        state_k = X[:, k]
        control_k = U[:, k]
        state_next = X[:, k+1]
        control_next = U[:, k+1]

        f_k = get_dynamics(state_k, control_k)
        f_next = get_dynamics(state_next, control_next)

        opti.subject_to(state_next == state_k + (dt / 2.0) * (f_k + f_next))

    # Path bounds
    opti.subject_to(opti.bounded(0.0, h, h_max))
    opti.subject_to(opti.bounded(V_min, V, V_max))
    opti.subject_to(opti.bounded(m_min, m, state_init[3]))
    opti.subject_to(opti.bounded(T_min, T, T_max_val))
    opti.subject_to(opti.bounded(gamma_min, gamma, gamma_max))

    # Maximize final mass (minimize fuel) + smoothness regularization
    smoothness_penalty = 1e-6 * ca.sumsqr(ca.diff(T)) + 1e-3 * ca.sumsqr(ca.diff(gamma))
    opti.minimize(-m[-1] + smoothness_penalty)

    # Initial Guesses
    opti.set_initial(x, np.linspace(state_init[0], 15000.0, N))
    opti.set_initial(h, np.linspace(state_init[1], h_target, N))
    opti.set_initial(V, np.linspace(state_init[2], V_target, N))
    opti.set_initial(m, np.linspace(state_init[3], 7600.0, N))
    opti.set_initial(T, np.full(N, 0.65 * T_max_val))
    opti.set_initial(gamma, np.full(N, np.deg2rad(5.0)))

    # Set print_level to 0 so it doesn't flood the console during the loop
    p_opts = {"expand": True}
    s_opts = {"max_iter": 500, "tol": 1e-6, "print_level": 0, "sb": "yes"}
    opti.solver('ipopt', p_opts, s_opts)

    start_time = time.time()
    try:
        sol = opti.solve()
        solve_time = time.time() - start_time
        m_final = sol.value(m[-1])
        fuel_used = state_init[3] - m_final
        return fuel_used, solve_time
    except RuntimeError:
        print(f"Solver failed for N={N}")
        return np.nan, np.nan

# ============================================================
# 3. Execution Loop
# ============================================================
if __name__ == "__main__":
    node_counts = [20, 40, 60, 80, 100, 150]
    fuel_results = []
    time_results = []

    print("--- Starting Mesh Refinement Analysis ---")
    print(f"{'Nodes (N)':<12} | {'Fuel Used (kg)':<18} | {'Solve Time (s)':<15}")
    print("-" * 50)

    for N in node_counts:
        f_used, s_time = solve_collocation(N)
        fuel_results.append(f_used)
        time_results.append(s_time)
        print(f"{N:<12} | {f_used:<18.4f} | {s_time:<15.4f}")

    # ============================================================
    # 4. Plotting the Convergence
    # ============================================================
    fig, ax1 = plt.subplots(figsize=(8, 5))

    color = 'tab:blue'
    ax1.set_xlabel('Number of Nodes (N)')
    ax1.set_ylabel('Fuel Consumed [kg]', color=color)
    ax1.plot(node_counts, fuel_results, marker='o', color=color, linewidth=2, label='Fuel')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True)

    # Instantiate a second axes that shares the same x-axis for Compute Time
    ax2 = ax1.twinx()
    color = 'tab:red'
    ax2.set_ylabel('Compute Time [s]', color=color)
    ax2.plot(node_counts, time_results, marker='s', color=color, linestyle='--', linewidth=2, label='Time')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title("Convergence Study: Mesh Refinement")
    fig.tight_layout()
    plt.show()