"""Pure equations for preliminary spacecraft electrical power subsystem sizing.

The implemented equations follow the uploaded class slides and user requirements:
solar flux, solar array power/area, eclipse energy, battery capacity, array
power required to support load and recharge, and energy balance by orbit.

Internal conventions:
- Solar flux in W/m^2.
- Time for energy calculations in hours when using Wh.
- Angles in degrees at the public function interface.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .validation import require_angle_cosine_valid, require_fraction, require_non_negative, require_positive

FS_1_AU = 1368.0  # W/m^2, as used in the slides


@dataclass
class EPSResult:
    """Container for electrical power subsystem calculation results."""

    value: float
    unit: str
    intermediates: dict[str, float]
    equations: list[str]
    warnings: list[str]


def solar_flux(r_au: float, convention: str = "inverse_square") -> float:
    """Return solar flux in W/m^2.

    Parameters
    ----------
    r_au:
        Distance from Sun in astronomical units.
    convention:
        "inverse_square" uses F = Fs/r_AU^2. This is the physically standard
        distance convention and the one used by default in the app.
        "slides_ratio" uses F = Fs*(R/RE)^2 when the user has already defined
        the ratio exactly as in the slide notation.
    """
    require_positive(r_au, "r_au")
    if convention == "inverse_square":
        return FS_1_AU / (r_au**2)
    if convention == "slides_ratio":
        return FS_1_AU * (r_au**2)
    raise ValueError("convention must be 'inverse_square' or 'slides_ratio'.")


def solar_array_power(
    flux_w_m2: float,
    area_m2: float,
    packing_factor: float,
    cell_efficiency: float,
    delta_loss: float,
    gamma_t_per_c: float,
    t_op_c: float,
    t_ref_c: float,
    incidence_angle_deg: float,
    annual_degradation: float,
    mission_life_years: float,
) -> float:
    """Return EOL/BOL solar array power in W.

    P = F*A*fp*eta*(1-delta_loss)*(1-gamma_T*(T_op-T_ref))*cos(theta)*(1-beta)^T_mission
    """
    require_positive(flux_w_m2, "flux_w_m2")
    require_positive(area_m2, "area_m2")
    require_fraction(packing_factor, "packing_factor", allow_zero=False)
    require_fraction(cell_efficiency, "cell_efficiency", allow_zero=False)
    require_fraction(delta_loss, "delta_loss")
    require_non_negative(gamma_t_per_c, "gamma_t_per_c")
    require_non_negative(annual_degradation, "annual_degradation")
    require_non_negative(mission_life_years, "mission_life_years")

    thermal_factor = 1.0 - gamma_t_per_c * (t_op_c - t_ref_c)
    if thermal_factor <= 0:
        raise ValueError("Thermal degradation factor is <= 0. Check gamma_T and operating temperature.")
    cos_theta = math.cos(math.radians(incidence_angle_deg))
    require_angle_cosine_valid(cos_theta)
    degradation_factor = (1.0 - annual_degradation) ** mission_life_years
    if degradation_factor < 0:
        raise ValueError("Annual degradation must be lower than 100%.")
    return flux_w_m2 * area_m2 * packing_factor * cell_efficiency * (1.0 - delta_loss) * thermal_factor * cos_theta * degradation_factor


def required_solar_array_area(
    required_power_w: float,
    flux_w_m2: float,
    packing_factor: float,
    cell_efficiency: float,
    delta_loss: float,
    gamma_t_per_c: float,
    t_op_c: float,
    t_ref_c: float,
    incidence_angle_deg: float,
    annual_degradation: float,
    mission_life_years: float,
) -> float:
    """Return required solar array area in m^2 by rearranging the power equation."""
    require_positive(required_power_w, "required_power_w")
    unit_power = solar_array_power(
        flux_w_m2=flux_w_m2,
        area_m2=1.0,
        packing_factor=packing_factor,
        cell_efficiency=cell_efficiency,
        delta_loss=delta_loss,
        gamma_t_per_c=gamma_t_per_c,
        t_op_c=t_op_c,
        t_ref_c=t_ref_c,
        incidence_angle_deg=incidence_angle_deg,
        annual_degradation=annual_degradation,
        mission_life_years=mission_life_years,
    )
    require_positive(unit_power, "specific generated power per square meter")
    return required_power_w / unit_power


def eclipse_energy_constant_load(load_power_w: float, eclipse_time_h: float) -> float:
    """Return required eclipse energy in Wh for a constant load: E = P_load*T_eclipse."""
    require_positive(load_power_w, "load_power_w")
    require_positive(eclipse_time_h, "eclipse_time_h")
    return load_power_w * eclipse_time_h


def integrate_power_curve_wh(time_h: np.ndarray, power_w: np.ndarray) -> float:
    """Return energy in Wh by trapezoidal integration of power over time in hours."""
    if len(time_h) < 2:
        raise ValueError("A power curve must have at least two data points.")
    if len(time_h) != len(power_w):
        raise ValueError("time_h and power_w must have the same length.")
    if np.any(np.diff(time_h) < 0):
        raise ValueError("time_h must be sorted in non-decreasing order.")
    if np.any(power_w < 0):
        raise ValueError("power_W values must be non-negative.")
    return float(np.trapezoid(power_w, time_h))


def read_power_curve_csv(file_or_path) -> pd.DataFrame:
    """Read a CSV with columns time_h and power_W and return a validated DataFrame."""
    df = pd.read_csv(file_or_path)
    required = {"time_h", "power_W"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV must contain columns: {', '.join(sorted(required))}. Missing: {', '.join(sorted(missing))}")
    df = df[["time_h", "power_W"]].dropna().sort_values("time_h")
    if df.empty or len(df) < 2:
        raise ValueError("CSV must contain at least two valid rows.")
    integrate_power_curve_wh(df["time_h"].to_numpy(dtype=float), df["power_W"].to_numpy(dtype=float))
    return df


def battery_capacity_wh(e_eclipse_wh: float, dod: float, eta_discharge: float) -> float:
    """Return required battery capacity in Wh: C_Wh = E_eclipse/(DOD*eta_discharge)."""
    require_positive(e_eclipse_wh, "e_eclipse_wh")
    require_fraction(dod, "dod", allow_zero=False)
    require_fraction(eta_discharge, "eta_discharge", allow_zero=False)
    return e_eclipse_wh / (dod * eta_discharge)


def battery_capacity_ah(capacity_wh: float, nominal_voltage_v: float) -> float:
    """Return battery capacity in Ah: C_Ah = C_Wh/V_nominal."""
    require_positive(capacity_wh, "capacity_wh")
    require_positive(nominal_voltage_v, "nominal_voltage_v")
    return capacity_wh / nominal_voltage_v


def solar_array_power_required_constant_load(
    load_power_w: float,
    t_sun_h: float,
    t_eclipse_h: float,
    eta_transmission: float,
    eta_charge: float,
) -> float:
    """Return required solar array power for continuous load and battery recharge.

    PSA = [P_load*T_sun/H + P_load*T_eclipse/(H*h)] / T_sun
    """
    require_positive(load_power_w, "load_power_w")
    require_positive(t_sun_h, "t_sun_h")
    require_non_negative(t_eclipse_h, "t_eclipse_h")
    require_fraction(eta_transmission, "eta_transmission", allow_zero=False)
    require_fraction(eta_charge, "eta_charge", allow_zero=False)
    return (load_power_w * t_sun_h / eta_transmission + load_power_w * t_eclipse_h / (eta_transmission * eta_charge)) / t_sun_h


def number_of_batteries(required_capacity: float, unit_capacity: float) -> int:
    """Return number of batteries: ceil(C_required/C_unit). Units must be consistent."""
    require_positive(required_capacity, "required_capacity")
    require_positive(unit_capacity, "unit_capacity")
    return int(math.ceil(required_capacity / unit_capacity))


def energy_balance(e_generated_wh: float, e_required_wh: float, e_recharge_wh: float = 0.0, losses_wh: float = 0.0) -> tuple[bool, float]:
    """Return whether E_generated >= E_required + E_recharge + losses and the margin in Wh."""
    require_non_negative(e_generated_wh, "e_generated_wh")
    require_non_negative(e_required_wh, "e_required_wh")
    require_non_negative(e_recharge_wh, "e_recharge_wh")
    require_non_negative(losses_wh, "losses_wh")
    required_total = e_required_wh + e_recharge_wh + losses_wh
    return e_generated_wh >= required_total, e_generated_wh - required_total


def cumulative_energy_curve(time_h: np.ndarray, power_w: np.ndarray) -> np.ndarray:
    """Return cumulative energy in Wh using trapezoidal integration increments."""
    if len(time_h) < 2:
        raise ValueError("A power curve must have at least two data points.")
    increments = 0.5 * (power_w[1:] + power_w[:-1]) * np.diff(time_h)
    return np.concatenate([[0.0], np.cumsum(increments)])


def solar_array_power_result(**kwargs) -> EPSResult:
    """Compute solar array power and return a structured result."""
    flux = solar_flux(kwargs["r_au"], kwargs.get("flux_convention", "inverse_square"))
    value = solar_array_power(
        flux_w_m2=flux,
        area_m2=kwargs["area_m2"],
        packing_factor=kwargs["packing_factor"],
        cell_efficiency=kwargs["cell_efficiency"],
        delta_loss=kwargs["delta_loss"],
        gamma_t_per_c=kwargs["gamma_t_per_c"],
        t_op_c=kwargs["t_op_c"],
        t_ref_c=kwargs["t_ref_c"],
        incidence_angle_deg=kwargs["incidence_angle_deg"],
        annual_degradation=kwargs["annual_degradation"],
        mission_life_years=kwargs["mission_life_years"],
    )
    thermal_factor = 1.0 - kwargs["gamma_t_per_c"] * (kwargs["t_op_c"] - kwargs["t_ref_c"])
    cos_theta = math.cos(math.radians(kwargs["incidence_angle_deg"]))
    degradation_factor = (1.0 - kwargs["annual_degradation"]) ** kwargs["mission_life_years"]
    warnings = []
    if thermal_factor < 0.8:
        warnings.append("Thermal degradation is high; verify cell data and temperature assumptions.")
    if cos_theta < 0.5:
        warnings.append("Incidence angle is large; generated power is strongly reduced.")
    return EPSResult(
        value=value,
        unit="W",
        intermediates={
            "F_W_m2": flux,
            "thermal_factor": thermal_factor,
            "cos_theta": cos_theta,
            "degradation_factor": degradation_factor,
        },
        equations=[
            r"F=\frac{F_s}{r_{AU}^2}",
            r"P=F A f_p \eta (1-\delta_{loss})[1-\gamma_T(T_{op}-T_{ref})]\cos\theta(1-\beta)^{T_{mission}}",
        ],
        warnings=warnings,
    )
