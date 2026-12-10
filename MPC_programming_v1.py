import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import pyomo.environ as pyo

from EV_availability_SSY226 import generate_ev_mobility

# 1. LOAD DATA
df = pd.read_csv("data_HL-T-sun_2021-2025.csv")
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values("datetime").reset_index(drop=True)

# Select simulation start date
start_date = pd.Timestamp("2023-06-01 00:00:00")

# Keep only data from the selected start date onwards
df = df[df["datetime"] >= start_date].reset_index(drop=True)

# Check that the selected date exists in the dataset
if df.empty:
    raise ValueError(f"No data available from {start_date} onwards")

print(f"Simulation starts at: {df['datetime'].iloc[0]}")

# Calculate timestep and demand
dt = df["datetime"].diff().dt.total_seconds().median() / 3600
demand = df["cons"].clip(lower=0).to_numpy() * dt

if not np.isclose(dt, 1.0):
    raise ValueError(f"Expected hourly data, but detected dt = {dt} hours")

# 2. SYSTEM PARAMETERS
simulation_steps = min(len(df), 7 * 24)

# PV system
PV_capacity = 20.0  # kWp
PV_efficiency = 0.90

# BESS
BESS_capacity = 15.0  # kWh
BESS_power_ch = 5.0  # kW
BESS_power_dis = 5.0  # kW

BESS_eta_ch = 0.98
BESS_eta_dis = 0.98

BESS_SOC_min = 0.10 * BESS_capacity
BESS_SOC_max = 0.90 * BESS_capacity
BESS_SOC_initial = 0.90 * BESS_capacity

# EV
EV_capacity = 60.0  # kWh
EV_power = 7.4  # kW
EV_eta_ch = 0.95
EV_eta_dis = 0.95

EV_beta = 1.0  # Maximum V2H/V2G discharge factor

EV_SOC_min = 0.10 * EV_capacity
EV_SOC_max = 0.90 * EV_capacity
EV_SOC_initial = 0.90 * EV_capacity

# EV minimum-energy requirement r_k (from the model plan)
EV_s_dep = 0.80  # required EV level at a departure hour
EV_s_park = 0.10  # parking margin removed (= EV minimum); was 0.40
# True: controller knows the EV schedule and driving energy over the horizon.
# False: original forecast (EV assumed away after next departure, no future driving).
EV_schedule_known = True

# EV driving
EV_consumption = 5.0 / 31.2  # kWh/km
EV_seed = 42

# Grid
Grid_power_max = 1000.0  # kW

# MPC
H = 24  # Prediction horizon [hours]

# Objective weights
# Priority order (supervisor feedback): grid import > curtailment > battery throughput.
# Export cost is placed between storage and curtailment, so surplus PV is
# stored first, then exported, and curtailed only as a last resort:
#   w3 (store) < w4 (export) < w2 (curtail) < w1 (import)
w1 = 1.0  # Grid import
w2 = 0.1  # PV curtailment
w3 = 0.01  # Battery throughput (BESS and EV, excluding driving)
w4 = 0.05  # Grid export
w5 = 0.0  # Extra cost on EV discharge (prioritizing BESS over EV)

# Solver
solver_name = "appsi_highs"

"""
# 3. PV GENERATION
irradiance = df["sun"].clip(lower=0).to_numpy()
PV_power = PV_capacity * irradiance * PV_efficiency
PV_power = np.minimum(PV_power, PV_capacity)
PV_energy = PV_power * dt
"""
# 3. PV GENERATION MODEL NEW
irradiance = df["sun"].clip(lower=0).to_numpy()
# Convert irradiance to W/m2 if sun is in kW/m2
G = irradiance * 1000
# Ambient temperature [°C]
T_ambient = df["temperature"].to_numpy()
# PV parameters
PV_NOCT = 45.0
PV_temp_coeff = -0.0041  # 1/°C
PV_reference_temp = 25.0
# Estimate PV cell temperature
T_cell = T_ambient + ((PV_NOCT - 20) / 800) * G
# Temperature correction
temp_factor = 1 + PV_temp_coeff * (T_cell - PV_reference_temp)
# PV generation [kW]
PV_power = PV_capacity * (G / 1000) * temp_factor * PV_efficiency
# Limit generation
PV_power = np.clip(PV_power, 0, PV_capacity)
# PV energy [kWh]
PV_energy = PV_power * dt

# 4. EV AVAILABILITY AND DRIVING PROFILE
# One extra horizon of schedule so the forecast covers the last MPC steps.
n_days = int(np.ceil((simulation_steps + H) / 24))
availability, departure_h, arrival_h, session_km, hourly_km = generate_ev_mobility(
    n_days=n_days,
    seed=EV_seed,
    km_mu=31.2,
    km_sigma=10.0,
    use_truncation=False,
    use_km_truncation=False,
)
# Convert hourly driving distance into hourly driving energy [kWh]
drive_h = hourly_km * EV_consumption


def compute_ev_requirement(availability):
    """Required minimum EV energy r[t] for the energy state at the start of hour t.

    r = s_dep * E_ev at a departure hour (first away hour),
        s_park * E_ev in the second half of a parking period,
        s_min * E_ev otherwise.
    Returns an array of length len(availability) + 1.
    """
    T = len(availability)
    r = np.full(T + 1, EV_SOC_min)
    t = 0
    while t < T:
        if availability[t] == 1:
            arrive = t
            while t < T and availability[t] == 1:
                t += 1
            depart = t  # first away hour (or T if still parked at the end)
            half = arrive + int(np.ceil((depart - arrive) / 2))
            r[half:depart] = EV_s_park * EV_capacity
            if depart < T:
                r[depart] = EV_s_dep * EV_capacity
        else:
            t += 1
    return r


EV_requirement = compute_ev_requirement(availability)


# 5. MPC OPTIMIZATION FUNCTION
def solve_mpc(demand_h, pv_h, availability_h, drive_h, r_h, soc_bess, soc_ev):
    """r_h[k] is the required minimum EV energy for state k+1."""

    N = min(len(demand_h), len(pv_h), len(availability_h), len(drive_h), len(r_h))
    m = pyo.ConcreteModel()
    m.T = pyo.RangeSet(0, N - 1)
    m.S = pyo.RangeSet(0, N)

    # DECISION VARIABLES
    # PV energy flows
    m.pv2h = pyo.Var(m.T, domain=pyo.NonNegativeReals)
    m.pv2bess = pyo.Var(m.T, domain=pyo.NonNegativeReals)
    m.pv2ev = pyo.Var(m.T, domain=pyo.NonNegativeReals)
    m.pv2g = pyo.Var(m.T, domain=pyo.NonNegativeReals)
    m.pv_curt = pyo.Var(m.T, domain=pyo.NonNegativeReals)

    # Grid energy flows
    m.g2h = pyo.Var(m.T, domain=pyo.NonNegativeReals)
    m.g2ev = pyo.Var(m.T, domain=pyo.NonNegativeReals)
    m.g2bess = pyo.Var(m.T, domain=pyo.NonNegativeReals)

    # BESS energy flows
    m.bess2h = pyo.Var(m.T, domain=pyo.NonNegativeReals)
    m.bess2ev = pyo.Var(m.T, domain=pyo.NonNegativeReals)
    m.bess2g = pyo.Var(m.T, domain=pyo.NonNegativeReals)

    # EV energy flows
    m.ev2h = pyo.Var(m.T, domain=pyo.NonNegativeReals)
    m.ev2g = pyo.Var(m.T, domain=pyo.NonNegativeReals)

    # EV mobility parameters for the current MPC horizon
    m.drive = pyo.Param(m.T, initialize={k: float(drive_h[k]) for k in range(N)})
    m.availability = pyo.Param(
        m.T, initialize={k: int(availability_h[k]) for k in range(N)}
    )

    # Total grid exchange
    m.grid_import = pyo.Var(m.T, domain=pyo.NonNegativeReals)
    m.grid_export = pyo.Var(m.T, domain=pyo.NonNegativeReals)

    # Stored energy
    m.soc_bess = pyo.Var(m.S, bounds=(BESS_SOC_min, BESS_SOC_max))
    m.soc_ev = pyo.Var(m.S, bounds=(EV_SOC_min, EV_SOC_max))

    # BINARY VARIABLES
    # BESS operating mode
    m.bess_ch_mode = pyo.Var(m.T, domain=pyo.Binary)
    m.bess_dis_mode = pyo.Var(m.T, domain=pyo.Binary)

    # EV operating mode
    m.ev_ch_mode = pyo.Var(m.T, domain=pyo.Binary)
    m.ev_dis_mode = pyo.Var(m.T, domain=pyo.Binary)

    # Grid operating mode
    m.grid_mode = pyo.Var(m.T, domain=pyo.Binary)

    # INITIAL SOC CONDITIONS
    m.initial_bess = pyo.Constraint(expr=m.soc_bess[0] == soc_bess)
    m.initial_ev = pyo.Constraint(expr=m.soc_ev[0] == soc_ev)

    # PV ENERGY BALANCE
    def pv_balance(m, k):
        return (
            m.pv2h[k] + m.pv2bess[k] + m.pv2ev[k] + m.pv2g[k] + m.pv_curt[k] == pv_h[k]
        )

    m.pv_balance = pyo.Constraint(m.T, rule=pv_balance)

    # HOUSEHOLD ENERGY BALANCE
    def house_balance(m, k):
        return m.pv2h[k] + m.bess2h[k] + m.ev2h[k] + m.g2h[k] == demand_h[k]

    m.house_balance = pyo.Constraint(m.T, rule=house_balance)

    # BESS ENERGY DYNAMICS
    def bess_soc(m, k):
        return (
            m.soc_bess[k + 1]
            == m.soc_bess[k]
            + BESS_eta_ch * (m.pv2bess[k] + m.g2bess[k])
            - (m.bess2h[k] + m.bess2ev[k] + m.bess2g[k]) / BESS_eta_dis
        )

    m.bess_soc = pyo.Constraint(m.T, rule=bess_soc)

    # BESS charging power limit
    def bess_charge_limit(m, k):
        return m.pv2bess[k] + m.g2bess[k] <= BESS_power_ch * dt * m.bess_ch_mode[k]

    m.bess_charge_limit = pyo.Constraint(m.T, rule=bess_charge_limit)

    # BESS discharging power limit
    def bess_discharge_limit(m, k):
        return (
            m.bess2h[k] + m.bess2ev[k] + m.bess2g[k]
            <= BESS_power_dis * dt * m.bess_dis_mode[k]
        )

    m.bess_discharge_limit = pyo.Constraint(m.T, rule=bess_discharge_limit)

    # Prevent simultaneous BESS charging/discharging
    def bess_mode_limit(m, k):
        return m.bess_ch_mode[k] + m.bess_dis_mode[k] <= 1

    m.bess_mode_limit = pyo.Constraint(m.T, rule=bess_mode_limit)

    # EV ENERGY DYNAMICS
    def ev_soc(m, k):
        return (
            m.soc_ev[k + 1]
            == m.soc_ev[k]
            + EV_eta_ch * (m.pv2ev[k] + m.bess2ev[k] + m.g2ev[k])
            - (m.ev2h[k] + m.ev2g[k]) / EV_eta_dis
            - m.drive[k]
        )

    m.ev_soc = pyo.Constraint(m.T, rule=ev_soc)

    # EV minimum-energy requirement (departure level / parking margin)
    m.r = pyo.Param(m.T, initialize={k: float(r_h[k]) for k in range(N)})

    def ev_requirement(m, k):
        return m.soc_ev[k + 1] >= m.r[k]

    m.ev_requirement = pyo.Constraint(m.T, rule=ev_requirement)

    # EV charging power and availability
    def ev_charge_limit(m, k):
        return (
            m.pv2ev[k] + m.bess2ev[k] + m.g2ev[k]
            <= m.availability[k] * EV_power * dt * m.ev_ch_mode[k]
        )

    m.ev_charge_limit = pyo.Constraint(m.T, rule=ev_charge_limit)

    # EV discharging power and availability
    def ev_discharge_limit(m, k):
        return (
            m.ev2h[k] + m.ev2g[k]
            <= EV_beta * m.availability[k] * EV_power * dt * m.ev_dis_mode[k]
        )

    m.ev_discharge_limit = pyo.Constraint(m.T, rule=ev_discharge_limit)

    # Prevent simultaneous EV charging/discharging
    def ev_mode_limit(m, k):
        return m.ev_ch_mode[k] + m.ev_dis_mode[k] <= 1

    m.ev_mode_limit = pyo.Constraint(m.T, rule=ev_mode_limit)

    # GRID ENERGY BALANCE
    def grid_import_balance(m, k):
        return m.grid_import[k] == m.g2h[k] + m.g2ev[k] + m.g2bess[k]

    m.grid_import_balance = pyo.Constraint(m.T, rule=grid_import_balance)

    def grid_export_balance(m, k):
        return m.grid_export[k] == m.pv2g[k] + m.bess2g[k] + m.ev2g[k]

    m.grid_export_balance = pyo.Constraint(m.T, rule=grid_export_balance)

    # Grid import limit
    def grid_import_limit(m, k):
        return m.grid_import[k] <= Grid_power_max * dt * m.grid_mode[k]

    m.grid_import_limit = pyo.Constraint(m.T, rule=grid_import_limit)

    # Grid export limit
    def grid_export_limit(m, k):
        return m.grid_export[k] <= Grid_power_max * dt * (1 - m.grid_mode[k])

    m.grid_export_limit = pyo.Constraint(m.T, rule=grid_export_limit)

    # TERMINAL SOC CONDITION
    m.terminal_bess = pyo.Constraint(expr=m.soc_bess[N] >= BESS_SOC_min)
    m.terminal_ev = pyo.Constraint(expr=m.soc_ev[N] >= EV_SOC_min)

    # OBJECTIVE FUNCTION
    def objective(m):
        total_grid_import = sum(m.grid_import[k] for k in m.T)
        total_pv_curtailment = sum(m.pv_curt[k] for k in m.T)
        total_bess_throughput = sum(
            m.pv2bess[k] + m.g2bess[k] + m.bess2h[k] + m.bess2ev[k] + m.bess2g[k]
            for k in m.T
        )
        # EV throughput (charging + V2H/V2G), driving excluded
        total_ev_throughput = sum(
            m.pv2ev[k] + m.bess2ev[k] + m.g2ev[k] + m.ev2h[k] + m.ev2g[k]
            for k in m.T
        )
        total_ev_discharge = sum(m.ev2h[k] + m.ev2g[k] for k in m.T)
        total_grid_export = sum(m.grid_export[k] for k in m.T)
        return (
            w1 * total_grid_import
            + w2 * total_pv_curtailment
            + w3 * (total_bess_throughput + total_ev_throughput)
            + w4 * total_grid_export
            + w5 * total_ev_discharge
        )

    m.objective = pyo.Objective(rule=objective, sense=pyo.minimize)

    # SOLVE
    solver = pyo.SolverFactory(solver_name)
    if not solver.available(exception_flag=False):
        raise RuntimeError(
            f"Solver '{solver_name}' is not available. Install Pyomo and highspy."
        )
    results = solver.solve(m, tee=False, load_solutions=False)
    # print("Solver status:", results.solver.status)
    # print("Termination condition:", results.solver.termination_condition)
    if results.solver.termination_condition != pyo.TerminationCondition.optimal:
        print("MPC optimization failed!")
        print("\n--- MPC DEBUG ---")
        print("Initial BESS SOC:", soc_bess)
        print("Initial EV SOC:", soc_ev)
        print("Demand:", demand_h)
        print("PV:", pv_h)
        print("EV availability:", availability_h)
        print("EV driving:", drive_h)
        print("-----------------\n")
        return None
    m.solutions.load_from(results)

    # RETURN FIRST CONTROL ACTION
    return {
        "grid_import": pyo.value(m.grid_import[0]),
        "grid_export": pyo.value(m.grid_export[0]),
        "pv2h": pyo.value(m.pv2h[0]),
        "pv2bess": pyo.value(m.pv2bess[0]),
        "pv2ev": pyo.value(m.pv2ev[0]),
        "pv2g": pyo.value(m.pv2g[0]),
        "pv_curt": pyo.value(m.pv_curt[0]),
        "g2h": pyo.value(m.g2h[0]),
        "g2ev": pyo.value(m.g2ev[0]),
        "g2bess": pyo.value(m.g2bess[0]),
        "bess2h": pyo.value(m.bess2h[0]),
        "bess2ev": pyo.value(m.bess2ev[0]),
        "bess2g": pyo.value(m.bess2g[0]),
        "ev2h": pyo.value(m.ev2h[0]),
        "ev2g": pyo.value(m.ev2g[0]),
        "soc_bess": pyo.value(m.soc_bess[1]),
        "soc_ev": pyo.value(m.soc_ev[1]),
    }


# 6. MPC SIMULATION
soc_bess = BESS_SOC_initial
soc_ev = EV_SOC_initial
results = []


def get_ev_availability_forecast(k, end, availability):
    horizon = end - k
    # Assume EV is unavailable throughout the horizon
    availability_forecast = np.zeros(horizon)
    # If EV is currently at home:
    if availability[k]:
        # Determine the next departure
        j = k
        while j < len(availability) and availability[j]:
            j += 1
        # The controller knows the EV is available until its next departure
        known_home_steps = min(j, end) - k
        availability_forecast[:known_home_steps] = 1
    # If EV is away, the entire forecast remains zero. The controller does not know when it will return.
    return availability_forecast


for k in range(simulation_steps):
    end = min(k + H, len(df), len(availability))
    demand_h = demand[k:end]
    pv_h = PV_energy[k:end]
    if EV_schedule_known:
        availability_window = availability[k:end]
        drive_window = drive_h[k:end]
    else:
        availability_window = get_ev_availability_forecast(k, end, availability)
        drive_window = np.zeros(end - k)
        drive_window[0] = drive_h[k]
    r_window = EV_requirement[k + 1:end + 1]
    solution = solve_mpc(
        demand_h, pv_h, availability_window, drive_window, r_window, soc_bess, soc_ev
    )
    if solution is None:
        print(f"MPC failed at simulation hour {k}")
        break
    # Apply only the first optimized action
    soc_bess = solution["soc_bess"]
    soc_ev = solution["soc_ev"]
    results.append(solution)


# 7. RESULTS
res = pd.DataFrame(results)
n_done = len(res)
res["datetime"] = df["datetime"].iloc[:n_done].to_numpy()
if n_done < simulation_steps:
    print(
        f"\nWARNING: simulation INCOMPLETE - only {n_done} of {simulation_steps} "
        "hours solved. Totals below cover the solved hours only."
    )
total_demand = (demand[:n_done] + drive_h[:n_done]).sum()
total_grid_import = res["grid_import"].sum()
total_grid_export = res["grid_export"].sum()
energy_autonomy = (
    (1 - total_grid_import / total_demand) * 100 if total_demand > 0 else np.nan
)
print("--------------------------------")
print("MPC Simulation Results")
print("--------------------------------")
print(f"Grid import: {total_grid_import:.2f} kWh")
print(f"Grid export: {total_grid_export:.2f} kWh")
print(f"PV curtailment: {res['pv_curt'].sum():.2f} kWh")
print(f"PV export: {res['pv2g'].sum():.2f} kWh")
print(f"Energy autonomy: {energy_autonomy:.2f} %")
print("\nNumber of simulation results:", len(res))
print("Available columns:")
print(res.columns.tolist())


# 8. PLOTS


# Plot 1: SOC with minimum and maximum limits

fig1 = go.Figure()

# BESS SOC
fig1.add_trace(
    go.Scatter(
        x=res["datetime"],
        y=res["soc_bess"],
        name="BESS SOC",
        mode="lines",
        line={"color": "#1f77b4", "width": 2},
    )
)

# BESS minimum SOC
fig1.add_trace(
    go.Scatter(
        x=res["datetime"],
        y=[BESS_SOC_min] * len(res),
        name="BESS Min SOC",
        mode="lines",
        line={"color": "#1f77b4", "width": 1.5, "dash": "dash"},
    )
)

# BESS maximum SOC
fig1.add_trace(
    go.Scatter(
        x=res["datetime"],
        y=[BESS_SOC_max] * len(res),
        name="BESS Max SOC",
        mode="lines",
        line={"color": "#1f77b4", "width": 1.5, "dash": "dash"},
    )
)

# EV SOC
fig1.add_trace(
    go.Scatter(
        x=res["datetime"],
        y=res["soc_ev"],
        name="EV SOC",
        mode="lines",
        line={"color": "#ff7f0e", "width": 2},
    )
)

# EV required minimum energy r_k (soc_ev in res is the state after each hour)
fig1.add_trace(
    go.Scatter(
        x=res["datetime"],
        y=EV_requirement[1 : n_done + 1],
        name="EV Required Min (r_k)",
        mode="lines",
        line={"color": "#d62728", "width": 1.5, "dash": "dot", "shape": "hv"},
    )
)

# EV minimum SOC
fig1.add_trace(
    go.Scatter(
        x=res["datetime"],
        y=[EV_SOC_min] * len(res),
        name="EV Min SOC",
        mode="lines",
        line={"color": "#ff7f0e", "width": 1.5, "dash": "dash"},
    )
)

# EV maximum SOC
fig1.add_trace(
    go.Scatter(
        x=res["datetime"],
        y=[EV_SOC_max] * len(res),
        name="EV Max SOC",
        mode="lines",
        line={"color": "#ff7f0e", "width": 1.5, "dash": "dash"},
    )
)

fig1.update_layout(
    title="Battery State of Charge and Operating Limits",
    xaxis_title="Time",
    yaxis_title="Stored Energy [kWh]",
    template="plotly_white",
    hovermode="x unified",
    height=600,
    legend={
        "orientation": "h",
        "yanchor": "bottom",
        "y": 1.02,
        "xanchor": "center",
        "x": 0.5,
    },
)


# Plot 2: Grid import/export
fig2 = go.Figure()

fig2.add_trace(
    go.Scatter(
        x=res["datetime"], y=res["grid_import"], name="Grid Import", mode="lines"
    )
)

fig2.add_trace(
    go.Scatter(
        x=res["datetime"], y=res["grid_export"], name="Grid Export", mode="lines"
    )
)

fig2.update_layout(
    title="Grid Import and Export",
    xaxis_title="Time",
    yaxis_title="Energy [kWh]",
    template="plotly_white",
    hovermode="x unified",
    height=500,
    legend={"orientation": "h", "y": 1.08},
)


# Plot 3: Energy flows - individual subplots

from plotly.subplots import make_subplots

flow_groups = {
    "PV Energy Flows": ["pv_production", "pv2h", "pv2bess", "pv2ev", "pv2g", "pv_curt"],
    "Grid Energy Flows": ["g2h", "g2ev", "g2bess"],
    "BESS Energy Flows": ["bess2h", "bess2ev", "bess2g"],
    "EV Energy Flows": ["ev2h", "ev2g"],
}

# Create subplots
fig3 = make_subplots(
    rows=4,
    cols=1,
    subplot_titles=list(flow_groups.keys()),
    shared_xaxes=True,
    vertical_spacing=0.09,
)

# PV production
plot_data = res.copy()
plot_data["pv_production"] = PV_energy[: len(res)]

# Add energy flow traces
for row, (group_name, columns) in enumerate(flow_groups.items(), start=1):
    for col in columns:
        if col == "pv_production":
            y_data = plot_data[col]
            display_name = "PV Production"
            line_style = {"color": "#2ca02c", "width": 2.5}

        else:
            y_data = res[col]
            display_name = col.upper()
            line_style = {"width": 1.8}

        fig3.add_trace(
            go.Scatter(
                x=res["datetime"],
                y=y_data,
                name=display_name,
                mode="lines",
                line=line_style,
                showlegend=True,
                legendgroup=group_name,
            ),
            row=row,
            col=1,
        )

    # Individual y-axis for each subplot
    fig3.update_yaxes(title_text="Energy [kWh]", rangemode="tozero", row=row, col=1)

    # Individual legend for each subplot
    fig3.update_layout(
        **{
            f"legend{row if row > 1 else ''}": {
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.0,
                "xanchor": "right",
                "x": 1,
            }
        }
    )

# Layout
fig3.update_layout(
    title="Energy Management and Energy Flows",
    template="plotly_white",
    hovermode="x unified",
    height=1250,
    margin={"t": 130, "b": 70},
)

fig3.update_xaxes(title_text="Time", row=4, col=1)


# Plot 4: EV availability and driving consumption

fig4 = make_subplots(specs=[[{"secondary_y": True}]])

# EV availability
fig4.add_trace(
    go.Scatter(
        x=df["datetime"].iloc[:simulation_steps],
        y=availability[:simulation_steps],
        name="EV Availability",
        mode="lines",
        line={"shape": "hv", "width": 2},
    ),
    secondary_y=False,
)

# EV driving consumption
fig4.add_trace(
    go.Bar(
        x=df["datetime"].iloc[:simulation_steps],
        y=drive_h[:simulation_steps],
        name="EV Driving Consumption",
        opacity=0.55,
    ),
    secondary_y=True,
)

fig4.update_layout(
    title="EV Availability and Driving Consumption",
    template="plotly_white",
    hovermode="x unified",
    height=550,
    legend={"orientation": "h", "y": 1.10},
)

fig4.update_xaxes(title_text="Time")

fig4.update_yaxes(
    title_text="EV Availability (1 = Home, 0 = Away)",
    tickmode="array",
    tickvals=[0, 1],
    range=[-0.1, 1.1],
    secondary_y=False,
)

fig4.update_yaxes(
    title_text="Driving Consumption [kWh]", rangemode="tozero", secondary_y=True
)

# Plot 5: consumption and weather data
fig5 = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.12,
    subplot_titles=("House Consumption", "Ambient Temperature and Solar Irradiation"),
    specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
)

# Subplot 1: House consumption
fig5.add_trace(
    go.Scatter(
        x=res["datetime"],
        y=df["cons"].iloc[: len(res)],
        name="House Consumption",
        mode="lines",
        line={"width": 2},
    ),
    row=1,
    col=1,
)
fig5.update_yaxes(title_text="Consumption [kW]", row=1, col=1)


# Subplot 2: Temperature and solar irradiation
fig5.add_trace(
    go.Scatter(
        x=res["datetime"],
        y=df["temperature"].iloc[: len(res)],
        name="Temperature",
        mode="lines",
        line={"width": 2},
    ),
    row=2,
    col=1,
    secondary_y=False,
)
fig5.add_trace(
    go.Scatter(
        x=res["datetime"],
        y=df["sun"].iloc[: len(res)],
        name="Solar Irradiation",
        mode="lines",
        line={"width": 2, "dash": "dot"},
    ),
    row=2,
    col=1,
    secondary_y=True,
)
fig5.update_yaxes(title_text="Temperature [°C]", row=2, col=1, secondary_y=False)
fig5.update_yaxes(
    title_text="Solar Irradiation [kW/m²]", row=2, col=1, secondary_y=True
)

fig5.update_xaxes(title_text="Time", row=2, col=1)
fig5.update_layout(
    title="House Consumption, Temperature and Solar Irradiation",
    height=750,
    hovermode="x unified",
    template="plotly_white",
    legend={
        "orientation": "h",
        "yanchor": "bottom",
        "y": 1.02,
        "xanchor": "center",
        "x": 0.5,
    },
)

# Save as HTML

# 9. SAVE PLOTS

plot_dir = "MPC_plots_v1"
os.makedirs(plot_dir, exist_ok=True)

pio.write_html(fig1, file=f"{plot_dir}/Battery_SOC.html", auto_open=False)
pio.write_html(fig2, file=f"{plot_dir}/Grid_Exchange.html", auto_open=False)
pio.write_html(fig3, file=f"{plot_dir}/Energy_Flows.html", auto_open=False)
pio.write_html(fig4, file=f"{plot_dir}/EV_availability.html", auto_open=False)
pio.write_html(fig5, file=f"{plot_dir}/Consumption_and_Weather.html", auto_open=False)

print(f"\nPlots successfully saved in {plot_dir}!")
