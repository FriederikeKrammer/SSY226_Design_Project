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
dt = df["datetime"].diff().dt.total_seconds().median() / 3600
demand = df["cons"].clip(lower=0).to_numpy() * dt

if not np.isclose(dt, 1.0):
    raise ValueError(f"Expected hourly data, but detected dt = {dt} hours")

# 2. SYSTEM PARAMETERS
simulation_steps = min(len(df), 365 * 24)

# PV system
PV_capacity = 20.0  # kWp
PV_efficiency = 0.90

# BESS
BESS_capacity = 1000.0  # kWh
BESS_power_ch = 15.0  # kW
BESS_power_dis = 15.0  # kW

BESS_eta_ch = 0.98
BESS_eta_dis = 0.98

BESS_SOC_min = 0.10 * BESS_capacity
BESS_SOC_max = 0.90 * BESS_capacity
BESS_SOC_initial = 0.90 * BESS_capacity

# EV
EV_capacity = 1000.0  # kWh
EV_power = 22.0  # kW
EV_eta_ch = 0.95
EV_eta_dis = 0.95

EV_beta = 1.0  # Maximum V2H/V2G discharge factor

EV_SOC_min = 0.10 * EV_capacity
EV_SOC_max = 0.90 * EV_capacity
EV_SOC_initial = 0.90 * EV_capacity

# EV driving
EV_consumption = 5.0 / 31.2  # kWh/km
EV_seed = 42

# Grid
Grid_power_max = 50.0  # kW

# MPC
H = 24  # Prediction horizon [hours]

# Objective weights
w1 = 1.0  # Grid import
w2 = 0.1  # PV curtailment
w3 = 0.01  # BESS throughput
w4 = 1.001  # Grid export
w5 = 0.1  # Prioritzing BESS over EV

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
n_days = int(np.ceil(simulation_steps / 24))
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


# 5. MPC OPTIMIZATION FUNCTION
def solve_mpc(demand_h, pv_h, availability_h, drive_h, soc_bess, soc_ev):

    N = min(len(demand_h), len(pv_h), len(availability_h), len(drive_h))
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
        total_ev_discharge = sum(m.ev2h[k] + m.ev2g[k] for k in m.T)
        total_grid_export = sum(m.grid_export[k] for k in m.T)
        return (
            w1 * total_grid_import
            + w2 * total_pv_curtailment
            + w3 * total_bess_throughput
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
    end = min(k + H, len(df))
    demand_h = demand[k:end]
    pv_h = PV_energy[k:end]
    availability_window = get_ev_availability_forecast(k, end, availability)
    drive_window = np.zeros(end - k)
    drive_window[0] = drive_h[k]
    solution = solve_mpc(
        demand_h, pv_h, availability_window, drive_window, soc_bess, soc_ev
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
res["datetime"] = df["datetime"].iloc[:simulation_steps].reset_index(drop=True)
total_demand = (demand[:simulation_steps] + drive_h[:simulation_steps]).sum()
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
# Plot 1: SOC
fig1 = go.Figure()
fig1.add_trace(
    go.Scatter(x=res["datetime"], y=res["soc_bess"], name="BESS SOC", mode="lines")
)
fig1.add_trace(
    go.Scatter(x=res["datetime"], y=res["soc_ev"], name="EV SOC", mode="lines")
)
fig1.update_layout(
    title="Battery State of Charge",
    xaxis_title="Time",
    yaxis_title="Stored Energy [kWh]",
    template="plotly_white",
    hovermode="x unified",
    height=650,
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
    title="Grid Energy Exchange",
    xaxis_title="Time",
    yaxis_title="Energy [kWh]",
    template="plotly_white",
    hovermode="x unified",
    height=650,
)

# Plot 3: Energy flows
fig3 = go.Figure()
flow_columns = [
    "pv2h",
    "pv2bess",
    "pv2ev",
    "pv2g",
    "pv_curt",
    "g2h",
    "g2ev",
    "g2bess",
    "bess2h",
    "bess2ev",
    "bess2g",
    "ev2h",
    "ev2g",
]
for col in flow_columns:
    fig3.add_trace(
        go.Scatter(x=res["datetime"], y=res[col], name=col.upper(), mode="lines")
    )
fig3.update_layout(
    title="Energy Management and Energy Flows",
    xaxis_title="Time",
    yaxis_title="Energy [kWh]",
    template="plotly_white",
    hovermode="x unified",
    height=750,
)

# Plot 4: EV availability
fig4 = go.Figure()
fig4.add_trace(
    go.Scatter(
        x=df["datetime"].iloc[:simulation_steps],
        y=availability[:simulation_steps],
        mode="lines",
        name="EV availability",
    )
)
fig4.update_layout(
    title="EV availability",
    xaxis_title="Time",
    yaxis_title="Availability (1 = home, 0 = away)",
    yaxis={"tickmode": "array", "tickvals": [0, 1]},
)

# 9. SAVE PLOTS
os.makedirs("MPC_plots", exist_ok=True)
pio.write_html(fig1, file="MPC_plots/Battery_SOC.html", auto_open=False)
pio.write_html(fig2, file="MPC_plots/Grid_Exchange.html", auto_open=False)
pio.write_html(fig3, file="MPC_plots/Energy_Flows.html", auto_open=False)
pio.write_html(fig4, file="MPC_plots/EV_availability.html", auto_open=False)
print("\nPlots successfully saved in MPC_plots!")
