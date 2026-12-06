"""PV model: irradiance + ambient temperature -> hourly PV generation.

Equations and parameters from the course handout (Scarabelot et al., 2021):

    T_cell(t) = T_amb(t) + (NOCT - 20) / 0.8 * sun(t)
    PV(t)     = PV_size * sun(t) * [1 + gamma_P * (T_cell(t) - T_STC)]

`sun` is in kW/m2. At standard test conditions the irradiance is 1 kW/m2, so a
PV_size in kWp times `sun` gives kW, and over one hour kWh.
"""

import pandas as pd

GAMMA_P = -0.0041  # power temperature coefficient, 1/degC
T_STC = 25.0  # cell temperature at standard test conditions, degC
NOCT = 45.0  # nominal operating cell temperature, degC


def cell_temperature(irradiance: pd.Series, temp_amb: pd.Series, noct: float = NOCT) -> pd.Series:
    """PV cell temperature in degC from irradiance (kW/m2) and ambient temperature (degC)."""
    return temp_amb + (noct - 20.0) / 0.8 * irradiance


def pv_generation(
    sun: pd.Series,
    temp_amb: pd.Series,
    pv_size_kwp: float,
    gamma_p: float = GAMMA_P,
    t_stc: float = T_STC,
    noct: float = NOCT,
) -> pd.Series:
    """Hourly PV energy in kWh (= average kW over the hour) for a system of `pv_size_kwp`."""
    t_cell = cell_temperature(sun, temp_amb, noct)
    return pv_size_kwp * sun * (1.0 + gamma_p * (t_cell - t_stc))


if __name__ == "__main__":
    print("PV model test")
    print("==============")
    print("PV generation for 1 kWp system at 1 kW/m2 and 25 degC ambient temperature:")
    print(pv_generation(pd.Series([1.0]), pd.Series([25.0]), pv_size_kwp=1.0))
