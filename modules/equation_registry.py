"""Equation and dependency registry for the Streamlit spacecraft sizing app.

Each CalculationMethod declares only the minimum user inputs needed for that route.
The UI reads this registry to show the corresponding input fields and then calls
the compute function. This keeps the equation dependencies explicit and easy to
extend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import math
import numpy as np
import pandas as pd

from . import communications as comm
from . import electrical_power as eps
from .units import db_to_linear, dbw_to_w, linear_to_db, w_to_dbw


@dataclass
class InputSpec:
    """Definition of one UI input needed by an equation route."""

    key: str
    label: str
    unit: str = ""
    default: float | int | str | None = None
    min_value: float | None = None
    help: str = ""
    kind: str = "number"  # number, select, csv_manual
    options: list[str] = field(default_factory=list)


@dataclass
class CalculationMethod:
    """Calculation route for a variable objective."""

    system: str
    target: str
    name: str
    description: str
    inputs: list[InputSpec]
    compute: Callable[[dict[str, Any]], dict[str, Any]]
    equations: list[str]


# ------------------------- Common helpers -------------------------

def _result(value: float, unit: str, intermediates: dict[str, Any], equations: list[str], warnings: list[str] | None = None) -> dict[str, Any]:
    return {
        "value": value,
        "unit": unit,
        "intermediates": intermediates,
        "equations": equations,
        "warnings": warnings or [],
    }


def _gain_db_from_inputs(data: dict[str, Any], prefix: str) -> tuple[float, dict[str, float]]:
    """Return antenna gain in dB from either direct dB input or diameter+efficiency+frequency."""
    mode = data.get(f"{prefix}_gain_mode", "Gain in dB")
    if mode == "Gain in dB":
        gain_db = float(data[f"{prefix}_gain_db"])
        return gain_db, {f"{prefix}_gain_dB": gain_db}
    lam = comm.wavelength(float(data["frequency_hz"]))
    gd = comm.directivity_circular(float(data[f"{prefix}_diameter_m"]), lam)
    g = comm.gain_power(float(data[f"{prefix}_eta"]), gd)
    return linear_to_db(g), {
        "lambda_m": lam,
        f"{prefix}_Gd_linear": gd,
        f"{prefix}_G_linear": g,
        f"{prefix}_gain_dB": linear_to_db(g),
    }


# ------------------------- Communications compute functions -------------------------

def calc_comm_wavelength(data: dict[str, Any]) -> dict[str, Any]:
    lam = comm.wavelength(float(data["frequency_hz"]))
    return _result(lam, "m", {"frequency_Hz": data["frequency_hz"]}, [r"\lambda=\frac{c}{f}"])


def calc_video_rate(data: dict[str, Any]) -> dict[str, Any]:
    raw = comm.raw_data_rate_video(data["width_px"], data["height_px"], data["fps"], data["bits_per_pixel"])
    ratio = data.get("compression_ratio", 1.0) or 1.0
    value = raw / ratio
    warnings = []
    if value > 1e9:
        warnings.append("The required data rate is above 1 Gbps; verify resolution, FPS, bits/pixel and compression.")
    return _result(
        value,
        "bit/s",
        {"R_raw_bps": raw, "compression_ratio": ratio},
        [r"R_{raw}=width\,height\,fps\,bpp", r"R=\frac{R_{raw}}{C}"]
    )


def calc_image_rate_time(data: dict[str, Any]) -> dict[str, Any]:
    raw_bits = data["width_px"] * data["height_px"] * data["bits_per_pixel"]
    ratio = data.get("compression_ratio", 1.0) or 1.0
    value = comm.data_rate_image_by_time(
        data["width_px"], data["height_px"], data["bits_per_pixel"], data["transmission_time_s"], ratio
    )
    return _result(
        value,
        "bit/s",
        {"image_bits_raw": raw_bits, "compression_ratio": ratio},
        [r"R=\frac{width\,height\,bpp}{t_{tx}\,C}"]
    )


def calc_image_rate_frequency(data: dict[str, Any]) -> dict[str, Any]:
    raw = data["width_px"] * data["height_px"] * data["bits_per_pixel"] * data["images_per_second"]
    ratio = data.get("compression_ratio", 1.0) or 1.0
    value = comm.data_rate_image_by_frequency(
        data["width_px"], data["height_px"], data["bits_per_pixel"], data["images_per_second"], ratio
    )
    return _result(
        value,
        "bit/s",
        {"R_raw_bps": raw, "compression_ratio": ratio},
        [r"R=\frac{width\,height\,bpp\,N_{img/s}}{C}"]
    )


def calc_compression_required_video(data: dict[str, Any]) -> dict[str, Any]:
    raw = comm.raw_data_rate_video(data["width_px"], data["height_px"], data["fps"], data["bits_per_pixel"])
    comp = comm.compression_required(raw, data["target_rate_bps"])
    warnings = []
    if comp < 1:
        warnings.append("Target rate is higher than raw rate; compression is not required by this equation.")
    return _result(comp, "dimensionless", {"R_raw_bps": raw, "R_target_bps": data["target_rate_bps"]}, [r"C=\frac{R_{raw}}{R_{target}}"] , warnings)


def calc_directivity_from_diameter(data: dict[str, Any]) -> dict[str, Any]:
    lam = comm.wavelength(data["frequency_hz"])
    gd = comm.directivity_circular(data["diameter_m"], lam)
    return _result(gd, "linear", {"lambda_m": lam, "Gd_dB": linear_to_db(gd)}, [r"G_d=\left(\frac{\pi D}{\lambda}\right)^2"])


def calc_power_gain_from_diameter(data: dict[str, Any]) -> dict[str, Any]:
    lam = comm.wavelength(data["frequency_hz"])
    gd = comm.directivity_circular(data["diameter_m"], lam)
    g = comm.gain_power(data["eta"], gd)
    return _result(g, "linear", {"lambda_m": lam, "Gd_linear": gd, "G_dB": linear_to_db(g)}, [r"G_d=\left(\frac{\pi D}{\lambda}\right)^2", r"G=\eta G_d"])


def calc_diameter_from_gain(data: dict[str, Any]) -> dict[str, Any]:
    lam = comm.wavelength(data["frequency_hz"])
    g_linear = db_to_linear(data["gain_db"]) if data.get("gain_input") == "dB" else data["gain_linear"]
    gd = comm.directivity_from_gain(g_linear, data["eta"])
    d = comm.diameter_from_directivity(gd, lam)
    return _result(d, "m", {"lambda_m": lam, "G_linear": g_linear, "Gd_linear": gd, "Gd_dB": linear_to_db(gd)}, [r"G_d=\frac{G}{\eta}", r"D=\frac{\lambda\sqrt{G_d}}{\pi}"])


def calc_free_space_loss(data: dict[str, Any]) -> dict[str, Any]:
    lam = comm.wavelength(data["frequency_hz"])
    lfs = comm.free_space_loss_db(data["distance_m"], lam)
    return _result(lfs, "dB", {"lambda_m": lam, "L_fs_linear": db_to_linear(lfs)}, [r"\lambda=\frac{c}{f}", r"L_{fs,dB}=20\log_{10}\left(\frac{4\pi S}{\lambda}\right)"])


def calc_received_power_with_gains(data: dict[str, Any]) -> dict[str, Any]:
    lam = comm.wavelength(data["frequency_hz"])
    lfs = comm.free_space_loss_db(data["distance_m"], lam)
    pr_dbw = comm.link_budget_pr_dbw(
        data["pt_dbw"], data["gt_db"], data["gr_db"], data["l_line_t_db"], data["l_line_r_db"], data["l_atm_db"], lfs, data.get("margin_db", 0.0)
    )
    warnings = []
    if pr_dbw < -180:
        warnings.append("Received power is extremely low; check whether distance is in m and frequency is in Hz.")
    return _result(dbw_to_w(pr_dbw), "W", {"lambda_m": lam, "L_fs_dB": lfs, "Pr_dBW": pr_dbw, "Pr_dBm": pr_dbw + 30}, [r"P_{r,dBW}=P_{t,dBW}+G_{t,dB}+G_{r,dB}-L_{l,t}-L_{l,r}-L_{atm}-L_{fs}-M"], warnings)


def calc_received_power_with_diameters(data: dict[str, Any]) -> dict[str, Any]:
    res = comm.received_power_from_link_with_diameters(
        pt_w=data["pt_w"], frequency_hz=data["frequency_hz"], distance_m=data["distance_m"],
        dt_m=data["dt_m"], dr_m=data["dr_m"], eta_t=data["eta_t"], eta_r=data["eta_r"],
        l_line_t_db=data["l_line_t_db"], l_line_r_db=data["l_line_r_db"], l_atm_db=data["l_atm_db"], margin_db=data.get("margin_db", 0.0)
    )
    return _result(res.value, res.unit, res.intermediates, res.equations, res.warnings)


def calc_ebn0_from_pr(data: dict[str, Any]) -> dict[str, Any]:
    pr_w = dbw_to_w(data["pr_dbw"]) if data.get("power_input") == "dBW" else data["pr_w"]
    pr_dbw = w_to_dbw(pr_w)
    ebn0 = comm.ebn0_linear(pr_w, data["data_rate_bps"], data["system_noise_temp_k"])
    return _result(ebn0, "linear", {"EbN0_dB": linear_to_db(ebn0), "Pr_dBW": pr_dbw}, [r"\frac{E_b}{N_0}=\frac{P_r}{R k_B T_s}", r"\left(\frac{E_b}{N_0}\right)_{dB}=P_{r,dBW}-10\log_{10}R-10\log_{10}(k_BT_s)"])


def calc_required_tx_power_for_ebn0(data: dict[str, Any]) -> dict[str, Any]:
    lam = comm.wavelength(data["frequency_hz"])
    lfs = comm.free_space_loss_db(data["distance_m"], lam)
    pr_req_dbw = comm.required_pr_dbw_for_ebn0(data["ebn0_required_db"], data["data_rate_bps"], data["system_noise_temp_k"])
    pt_dbw = comm.required_tx_power_dbw(
        pr_req_dbw, data["gt_db"], data["gr_db"], data["l_line_t_db"], data["l_line_r_db"], data["l_atm_db"], lfs, data.get("margin_db", 0.0)
    )
    warnings = []
    if pt_dbw > 60:
        warnings.append("Required transmit power exceeds 1 MW. This is probably not reasonable for many spacecraft links.")
    return _result(dbw_to_w(pt_dbw), "W", {"lambda_m": lam, "L_fs_dB": lfs, "Pr_required_dBW": pr_req_dbw, "Pt_required_dBW": pt_dbw}, [r"P_{r,req,dBW}=\left(\frac{E_b}{N_0}\right)_{req,dB}+10\log_{10}R+10\log_{10}(k_BT_s)", r"P_{t,dBW}=P_{r,req,dBW}-G_t-G_r+L_{l,t}+L_{l,r}+L_{atm}+L_{fs}+M"] , warnings)


def calc_required_tx_power_for_ebn0_with_diameters(data: dict[str, Any]) -> dict[str, Any]:
    lam = comm.wavelength(data["frequency_hz"])
    gt = comm.gain_power(data["eta_t"], comm.directivity_circular(data["dt_m"], lam))
    gr = comm.gain_power(data["eta_r"], comm.directivity_circular(data["dr_m"], lam))
    new = dict(data)
    new["gt_db"] = linear_to_db(gt)
    new["gr_db"] = linear_to_db(gr)
    base = calc_required_tx_power_for_ebn0(new)
    base["intermediates"].update({"Gt_dB": new["gt_db"], "Gr_dB": new["gr_db"], "Gt_linear": gt, "Gr_linear": gr})
    base["equations"] = [r"G_d=\left(\frac{\pi D}{\lambda}\right)^2", r"G=\eta G_d"] + base["equations"]
    return base


def calc_noise_teff_from_nf(data: dict[str, Any]) -> dict[str, Any]:
    f_linear = db_to_linear(data["noise_figure_db"]) if data.get("noise_figure_input") == "dB" else data["noise_figure_linear"]
    teff = comm.teff_from_noise_figure(f_linear, data.get("t0_k", 290.0))
    return _result(teff, "K", {"F_linear": f_linear, "F_dB": linear_to_db(f_linear), "T0_K": data.get("t0_k", 290.0)}, [r"T_{eff}=T_0(F-1)"])


def calc_atmospheric_loss(data: dict[str, Any]) -> dict[str, Any]:
    value = comm.atmospheric_loss_from_specific_attenuation(data["alpha_db_per_km"], data["path_length_km"])
    return _result(value, "dB", {"alpha_dB_per_km": data["alpha_db_per_km"], "path_length_km": data["path_length_km"]}, [r"L_{atm}=\alpha L"])


# ------------------------- EPS compute functions -------------------------

def calc_solar_flux(data: dict[str, Any]) -> dict[str, Any]:
    value = eps.solar_flux(data["r_au"], data.get("flux_convention", "inverse_square"))
    eq = r"F=\frac{F_s}{r_{AU}^2}" if data.get("flux_convention", "inverse_square") == "inverse_square" else r"F=F_s\left(\frac{R}{R_E}\right)^2"
    return _result(value, "W/m^2", {"Fs_W_m2": eps.FS_1_AU, "r_AU_or_ratio": data["r_au"]}, [eq])


def calc_sa_power(data: dict[str, Any]) -> dict[str, Any]:
    res = eps.solar_array_power_result(**data)
    return _result(res.value, res.unit, res.intermediates, res.equations, res.warnings)


def calc_required_area(data: dict[str, Any]) -> dict[str, Any]:
    flux = eps.solar_flux(data["r_au"], data.get("flux_convention", "inverse_square"))
    area = eps.required_solar_array_area(
        required_power_w=data["required_power_w"], flux_w_m2=flux, packing_factor=data["packing_factor"],
        cell_efficiency=data["cell_efficiency"], delta_loss=data["delta_loss"], gamma_t_per_c=data["gamma_t_per_c"],
        t_op_c=data["t_op_c"], t_ref_c=data["t_ref_c"], incidence_angle_deg=data["incidence_angle_deg"],
        annual_degradation=data["annual_degradation"], mission_life_years=data["mission_life_years"],
    )
    p_per_m2 = data["required_power_w"] / area
    return _result(area, "m^2", {"F_W_m2": flux, "P_per_m2_W_m2": p_per_m2}, [r"A=\frac{P_{required}}{F f_p \eta (1-\delta_{loss})[1-\gamma_T(T_{op}-T_{ref})]\cos\theta(1-\beta)^T}"])


def calc_eclipse_energy_constant(data: dict[str, Any]) -> dict[str, Any]:
    e = eps.eclipse_energy_constant_load(data["load_power_w"], data["eclipse_time_h"])
    return _result(e, "Wh", {"load_power_W": data["load_power_w"], "eclipse_time_h": data["eclipse_time_h"]}, [r"E_{eclipse}=P_{load}T_{eclipse}"])


def calc_energy_from_curve(data: dict[str, Any]) -> dict[str, Any]:
    df = data["curve_df"]
    e = eps.integrate_power_curve_wh(df["time_h"].to_numpy(dtype=float), df["power_W"].to_numpy(dtype=float))
    return _result(e, "Wh", {"n_points": len(df), "duration_h": float(df["time_h"].max() - df["time_h"].min())}, [r"E=\int P(t)\,dt"])


def calc_battery_capacity_constant_load(data: dict[str, Any]) -> dict[str, Any]:
    e = eps.eclipse_energy_constant_load(data["load_power_w"], data["eclipse_time_h"])
    cwh = eps.battery_capacity_wh(e, data["dod"], data["eta_discharge"])
    cah = eps.battery_capacity_ah(cwh, data["nominal_voltage_v"])
    return _result(cwh, "Wh", {"E_eclipse_Wh": e, "C_Ah": cah}, [r"E_{eclipse}=P_{load}T_{eclipse}", r"C_{Wh}=\frac{E_{eclipse}}{DOD\eta_{dis}}", r"C_{Ah}=\frac{C_{Wh}}{V_{nom}}"])


def calc_battery_capacity_from_energy(data: dict[str, Any]) -> dict[str, Any]:
    cwh = eps.battery_capacity_wh(data["e_eclipse_wh"], data["dod"], data["eta_discharge"])
    cah = eps.battery_capacity_ah(cwh, data["nominal_voltage_v"])
    return _result(cwh, "Wh", {"C_Ah": cah}, [r"C_{Wh}=\frac{E_{eclipse}}{DOD\eta_{dis}}", r"C_{Ah}=\frac{C_{Wh}}{V_{nom}}"])


def calc_capacity_ah(data: dict[str, Any]) -> dict[str, Any]:
    cah = eps.battery_capacity_ah(data["capacity_wh"], data["nominal_voltage_v"])
    return _result(cah, "Ah", {}, [r"C_{Ah}=\frac{C_{Wh}}{V_{nom}}"])


def calc_required_sa_power(data: dict[str, Any]) -> dict[str, Any]:
    psa = eps.solar_array_power_required_constant_load(
        data["load_power_w"], data["t_sun_h"], data["t_eclipse_h"], data["eta_transmission"], data["eta_charge"]
    )
    e_sun_load = data["load_power_w"] * data["t_sun_h"] / data["eta_transmission"]
    e_recharge = data["load_power_w"] * data["t_eclipse_h"] / (data["eta_transmission"] * data["eta_charge"])
    return _result(psa, "W", {"E_sun_load_Wh": e_sun_load, "E_recharge_Wh": e_recharge}, [r"P_{SA}=\frac{P_0T_S/H+P_0T_E/(Hh)}{T_S}"])


def calc_number_batteries(data: dict[str, Any]) -> dict[str, Any]:
    n = eps.number_of_batteries(data["required_capacity"], data["unit_capacity"])
    total = n * data["unit_capacity"]
    inter = {"total_installed_capacity": total}
    if data.get("mass_per_battery_kg"):
        inter["battery_mass_kg"] = n * data["mass_per_battery_kg"]
    return _result(n, "batteries", inter, [r"N_{batt}=\left\lceil\frac{C_{required}}{C_{unit}}\right\rceil"])


def calc_energy_balance_direct(data: dict[str, Any]) -> dict[str, Any]:
    ok, margin = eps.energy_balance(data["e_generated_wh"], data["e_required_wh"], data.get("e_recharge_wh", 0.0), data.get("losses_wh", 0.0))
    warnings = [] if ok else ["Energy balance is negative: generated energy is lower than required energy plus recharge and losses."]
    return _result(margin, "Wh margin", {"balance_ok": ok}, [r"E_{generated}\ge E_{required}+E_{recharge}+E_{losses}"], warnings)


def calc_degradation_temperature(data: dict[str, Any]) -> dict[str, Any]:
    factor = 1.0 - data["gamma_t_per_c"] * (data["t_op_c"] - data["t_ref_c"])
    warnings = []
    if factor <= 0:
        warnings.append("The thermal factor is non-positive; the input is not physically useful.")
    return _result(factor, "dimensionless", {"loss_percent": (1.0 - factor) * 100.0}, [r"f_T=1-\gamma_T(T_{op}-T_{ref})"], warnings)


def calc_degradation_annual(data: dict[str, Any]) -> dict[str, Any]:
    factor = (1.0 - data["annual_degradation"]) ** data["mission_life_years"]
    return _result(factor, "dimensionless", {"remaining_percent": factor * 100.0}, [r"f_{life}=(1-\beta)^{T_{mission}}"])


# ------------------------- Input definitions -------------------------

frequency = InputSpec("frequency_hz", "Frecuencia", "Hz", 12e9, 1.0, "Ingrese en Hz. Puede convertir GHz desde el panel lateral.")
distance = InputSpec("distance_m", "Distancia emisor-receptor", "m", 40_000e3, 1.0)
loss_t = InputSpec("l_line_t_db", "Pérdidas de línea Tx", "dB", 0.5, 0.0)
loss_r = InputSpec("l_line_r_db", "Pérdidas de línea Rx", "dB", 0.5, 0.0)
loss_atm = InputSpec("l_atm_db", "Pérdidas atmosféricas", "dB", 0.0, 0.0)
margin = InputSpec("margin_db", "Margen de link", "dB", 0.0, 0.0)

sa_common = [
    InputSpec("r_au", "Distancia al Sol", "AU", 1.0, 0.01, "Por defecto se usa F=Fs/r_AU²."),
    InputSpec("flux_convention", "Convención de flujo solar", "", "inverse_square", kind="select", options=["inverse_square", "slides_ratio"], help="inverse_square: F=Fs/r_AU². slides_ratio: F=Fs*(R/RE)^2, como está escrito en la diapositiva si se define esa razón."),
    InputSpec("packing_factor", "Factor de empaquetamiento fp", "fraction", 0.90, 0.0),
    InputSpec("cell_efficiency", "Eficiencia de celda η", "fraction", 0.20, 0.0),
    InputSpec("delta_loss", "Pérdidas generales δ_loss", "fraction", 0.05, 0.0),
    InputSpec("gamma_t_per_c", "Coef. degradación térmica γ_T", "1/°C", 0.005, 0.0),
    InputSpec("t_op_c", "Temperatura de operación", "°C", 42.0),
    InputSpec("t_ref_c", "Temperatura de referencia", "°C", 28.0),
    InputSpec("incidence_angle_deg", "Ángulo de incidencia solar θ", "deg", 0.0, 0.0),
    InputSpec("annual_degradation", "Degradación anual β", "fraction/year", 0.0, 0.0),
    InputSpec("mission_life_years", "Vida de misión", "years", 0.0, 0.0),
]


def build_registry() -> list[CalculationMethod]:
    """Return all available calculation methods."""
    methods: list[CalculationMethod] = []

    # Communications
    methods += [
        CalculationMethod("Communications", "Longitud de onda", "Desde frecuencia", "Calcula lambda con c/f.", [frequency], calc_comm_wavelength, [r"\lambda=c/f"]),
        CalculationMethod("Communications", "Tasa de datos requerida", "Video", "Rata para video con compresión opcional.", [
            InputSpec("width_px", "Ancho", "px", 1920, 1), InputSpec("height_px", "Alto", "px", 1080, 1),
            InputSpec("fps", "Cuadros por segundo", "fps", 30.0, 0.001), InputSpec("bits_per_pixel", "Bits por píxel", "bit/px", 24.0, 0.001),
            InputSpec("compression_ratio", "Factor de compresión", "dimensionless", 1.0, 0.0001),
        ], calc_video_rate, [r"R_{raw}=width\,height\,fps\,bpp", r"R=R_{raw}/C"]),
        CalculationMethod("Communications", "Tasa de datos requerida", "Imagen por tiempo de transmisión", "Rata para transmitir una imagen en un tiempo dado.", [
            InputSpec("width_px", "Ancho", "px", 1920, 1), InputSpec("height_px", "Alto", "px", 1080, 1),
            InputSpec("bits_per_pixel", "Bits por píxel", "bit/px", 24.0, 0.001), InputSpec("transmission_time_s", "Tiempo de transmisión por imagen", "s", 1.0, 0.0001),
            InputSpec("compression_ratio", "Factor de compresión", "dimensionless", 1.0, 0.0001),
        ], calc_image_rate_time, [r"R=width\,height\,bpp/(t_{tx}C)"]),
        CalculationMethod("Communications", "Tasa de datos requerida", "Imagen por imágenes/segundo", "Rata para una secuencia de imágenes.", [
            InputSpec("width_px", "Ancho", "px", 1920, 1), InputSpec("height_px", "Alto", "px", 1080, 1),
            InputSpec("bits_per_pixel", "Bits por píxel", "bit/px", 24.0, 0.001), InputSpec("images_per_second", "Imágenes por segundo", "1/s", 1.0, 0.0001),
            InputSpec("compression_ratio", "Factor de compresión", "dimensionless", 1.0, 0.0001),
        ], calc_image_rate_frequency, [r"R=width\,height\,bpp\,N_{img/s}/C"]),
        CalculationMethod("Communications", "Compresión requerida", "Desde video crudo y tasa objetivo", "Calcula C=Rraw/Rtarget.", [
            InputSpec("width_px", "Ancho", "px", 3840, 1), InputSpec("height_px", "Alto", "px", 2160, 1),
            InputSpec("fps", "Cuadros por segundo", "fps", 30.0, 0.001), InputSpec("bits_per_pixel", "Bits por píxel", "bit/px", 24.0, 0.001),
            InputSpec("target_rate_bps", "Tasa objetivo", "bit/s", 6e6, 1.0),
        ], calc_compression_required_video, [r"C=R_{raw}/R_{target}"]),
        CalculationMethod("Communications", "Ganancia directiva de antena", "Antena circular desde diámetro", "Calcula Gd para una antena circular.", [frequency, InputSpec("diameter_m", "Diámetro de antena", "m", 1.0, 0.0001)], calc_directivity_from_diameter, [r"G_d=(\pi D/\lambda)^2"]),
        CalculationMethod("Communications", "Ganancia de potencia de antena", "Desde diámetro y eficiencia", "Calcula G=eta*Gd.", [frequency, InputSpec("diameter_m", "Diámetro de antena", "m", 1.0, 0.0001), InputSpec("eta", "Eficiencia de apertura", "fraction", 0.55, 0.000001)], calc_power_gain_from_diameter, [r"G=\eta(\pi D/\lambda)^2"]),
        CalculationMethod("Communications", "Diámetro de antena", "Desde ganancia de potencia requerida", "Despeja D desde G y eta.", [frequency, InputSpec("gain_input", "Tipo de entrada de ganancia", "", "dB", kind="select", options=["dB", "linear"]), InputSpec("gain_db", "Ganancia de potencia", "dB", 30.0), InputSpec("gain_linear", "Ganancia de potencia", "linear", 1000.0, 0.000001), InputSpec("eta", "Eficiencia de apertura", "fraction", 0.55, 0.000001)], calc_diameter_from_gain, [r"D=\lambda\sqrt{G/\eta}/\pi"]),
        CalculationMethod("Communications", "Pérdida espacial", "Desde frecuencia y distancia", "Calcula Lfs en dB.", [frequency, distance], calc_free_space_loss, [r"L_{fs,dB}=20\log_{10}(4\pi S/\lambda)"]),
        CalculationMethod("Communications", "Potencia recibida", "Link budget con ganancias en dB", "Calcula Pr usando Pt, ganancias y pérdidas en dB.", [
            InputSpec("pt_dbw", "Potencia transmitida", "dBW", 10.0), InputSpec("gt_db", "Ganancia Tx", "dB", 20.0), InputSpec("gr_db", "Ganancia Rx", "dB", 30.0), frequency, distance, loss_t, loss_r, loss_atm, margin,
        ], calc_received_power_with_gains, [r"P_r=P_t+G_t+G_r-L_{l,t}-L_{l,r}-L_{atm}-L_{fs}-M"]),
        CalculationMethod("Communications", "Potencia recibida", "Link budget con diámetros de antena", "Calcula ganancias intermedias desde diámetros y eficiencias.", [
            InputSpec("pt_w", "Potencia transmitida", "W", 10.0, 0.000001), frequency, distance,
            InputSpec("dt_m", "Diámetro antena Tx", "m", 1.0, 0.0001), InputSpec("dr_m", "Diámetro antena Rx", "m", 1.0, 0.0001),
            InputSpec("eta_t", "Eficiencia antena Tx", "fraction", 0.55, 0.000001), InputSpec("eta_r", "Eficiencia antena Rx", "fraction", 0.55, 0.000001), loss_t, loss_r, loss_atm, margin,
        ], calc_received_power_with_diameters, [r"G=\eta(\pi D/\lambda)^2", r"P_r=P_t+G_t+G_r-L"]),
        CalculationMethod("Communications", "Relación señal/ruido o Eb/N0", "Desde potencia recibida", "Calcula Eb/N0 con Pr, R y Ts.", [
            InputSpec("power_input", "Tipo de entrada de potencia recibida", "", "dBW", kind="select", options=["dBW", "W"]),
            InputSpec("pr_dbw", "Potencia recibida", "dBW", -120.0), InputSpec("pr_w", "Potencia recibida", "W", 1e-12, 1e-30),
            InputSpec("data_rate_bps", "Tasa de datos", "bit/s", 80e3, 1.0), InputSpec("system_noise_temp_k", "Temperatura de ruido del sistema", "K", 290.0, 0.001),
        ], calc_ebn0_from_pr, [r"E_b/N_0=P_r/(Rk_BT_s)"]),
        CalculationMethod("Communications", "Potencia transmitida requerida", "Desde Eb/N0 requerido y ganancias", "Calcula Pt requerida con presupuesto de link.", [
            InputSpec("ebn0_required_db", "Eb/N0 requerido", "dB", 10.0), InputSpec("data_rate_bps", "Tasa de datos", "bit/s", 80e3, 1.0), InputSpec("system_noise_temp_k", "Temperatura de ruido del sistema", "K", 290.0, 0.001),
            InputSpec("gt_db", "Ganancia Tx", "dB", 20.0), InputSpec("gr_db", "Ganancia Rx", "dB", 30.0), frequency, distance, loss_t, loss_r, loss_atm, margin,
        ], calc_required_tx_power_for_ebn0, [r"P_{r,req}=Eb/N0+10\log R+10\log(k_BT_s)", r"P_t=P_{r,req}-G_t-G_r+L+M"]),
        CalculationMethod("Communications", "Potencia transmitida requerida", "Desde Eb/N0 requerido y diámetros", "Calcula ganancias desde diámetros y luego Pt requerida.", [
            InputSpec("ebn0_required_db", "Eb/N0 requerido", "dB", 10.0), InputSpec("data_rate_bps", "Tasa de datos", "bit/s", 80e3, 1.0), InputSpec("system_noise_temp_k", "Temperatura de ruido del sistema", "K", 290.0, 0.001),
            frequency, distance, InputSpec("dt_m", "Diámetro antena Tx", "m", 1.0, 0.0001), InputSpec("dr_m", "Diámetro antena Rx", "m", 1.0, 0.0001),
            InputSpec("eta_t", "Eficiencia antena Tx", "fraction", 0.55, 0.000001), InputSpec("eta_r", "Eficiencia antena Rx", "fraction", 0.55, 0.000001), loss_t, loss_r, loss_atm, margin,
        ], calc_required_tx_power_for_ebn0_with_diameters, [r"G=\eta(\pi D/\lambda)^2", r"P_t=P_{r,req}-G_t-G_r+L+M"]),
        CalculationMethod("Communications", "Temperatura de ruido equivalente", "Desde noise figure", "Calcula Teff a partir de F.", [
            InputSpec("noise_figure_input", "Tipo de entrada de F", "", "dB", kind="select", options=["dB", "linear"]), InputSpec("noise_figure_db", "Noise figure", "dB", 0.41), InputSpec("noise_figure_linear", "Noise figure", "linear", 1.1, 1.0), InputSpec("t0_k", "Temperatura de referencia", "K", 290.0, 0.001),
        ], calc_noise_teff_from_nf, [r"T_{eff}=T_0(F-1)"]),
        CalculationMethod("Communications", "Pérdidas atmosféricas", "Coeficiente de atenuación suministrado", "No asume modelo oculto; usa alpha en dB/km.", [InputSpec("alpha_db_per_km", "Coeficiente de atenuación α", "dB/km", 0.0, 0.0), InputSpec("path_length_km", "Longitud del trayecto afectado", "km", 4.0, 0.0)], calc_atmospheric_loss, [r"L_{atm}=\alpha L"]),
    ]

    # EPS
    methods += [
        CalculationMethod("Electrical Power", "Flujo solar", "Desde distancia al Sol", "Calcula el flujo solar.", [sa_common[0], sa_common[1]], calc_solar_flux, [r"F=F_s/r_{AU}^2"]),
        CalculationMethod("Electrical Power", "Potencia generada por el arreglo solar", "Ecuación completa de panel", "Calcula potencia del arreglo con pérdidas, temperatura, ángulo y degradación.", [InputSpec("area_m2", "Área del arreglo solar", "m^2", 1.0, 0.0001)] + sa_common, calc_sa_power, [r"P=F A f_p \eta (1-\delta)[1-\gamma_T(T_{op}-T_{ref})]\cos\theta(1-\beta)^T"]),
        CalculationMethod("Electrical Power", "Área del arreglo solar", "Desde potencia requerida", "Despeja el área necesaria del arreglo.", [InputSpec("required_power_w", "Potencia requerida", "W", 1000.0, 0.0001)] + sa_common, calc_required_area, [r"A=P_{req}/(F f_p\eta(1-\delta)f_T\cos\theta f_{life})"]),
        CalculationMethod("Electrical Power", "Potencia requerida del arreglo solar", "Carga constante y recarga de baterías", "Calcula PSA para sostener la carga durante sol y recargar eclipse.", [
            InputSpec("load_power_w", "Potencia de carga", "W", 1500.0, 0.0001), InputSpec("t_sun_h", "Duración iluminación", "h", 22.8, 0.0001), InputSpec("t_eclipse_h", "Duración eclipse", "h", 1.2, 0.0), InputSpec("eta_transmission", "Eficiencia de transmisión H", "fraction", 0.94, 0.000001), InputSpec("eta_charge", "Eficiencia de carga h", "fraction", 0.92, 0.000001),
        ], calc_required_sa_power, [r"P_{SA}=\frac{P_0T_S/H+P_0T_E/(Hh)}{T_S}"]),
        CalculationMethod("Electrical Power", "Energía requerida durante eclipse", "Carga constante", "Eclipse energy for constant load.", [InputSpec("load_power_w", "Potencia de carga", "W", 1500.0, 0.0001), InputSpec("eclipse_time_h", "Duración del eclipse", "h", 1.2, 0.0001)], calc_eclipse_energy_constant, [r"E=P_{load}T_E"]),
        CalculationMethod("Electrical Power", "Energía requerida durante eclipse", "Curva P(t)", "Integra una curva time_h,power_W.", [InputSpec("curve_df", "Curva de potencia", "CSV/manual", kind="csv_manual")], calc_energy_from_curve, [r"E=\int P(t)dt"]),
        CalculationMethod("Electrical Power", "Capacidad de baterías en Wh", "Desde carga constante en eclipse", "Calcula energía y capacidad Wh/Ah.", [InputSpec("load_power_w", "Potencia de carga", "W", 1500.0, 0.0001), InputSpec("eclipse_time_h", "Duración del eclipse", "h", 1.2, 0.0001), InputSpec("dod", "DOD", "fraction", 0.8, 0.000001), InputSpec("eta_discharge", "Eficiencia de descarga", "fraction", 0.94, 0.000001), InputSpec("nominal_voltage_v", "Voltaje nominal", "V", 28.0, 0.0001)], calc_battery_capacity_constant_load, [r"C_{Wh}=E/(DOD\eta_{dis})"]),
        CalculationMethod("Electrical Power", "Capacidad de baterías en Wh", "Desde energía de eclipse", "Calcula capacidad Wh/Ah desde energía conocida.", [InputSpec("e_eclipse_wh", "Energía de eclipse", "Wh", 1800.0, 0.0001), InputSpec("dod", "DOD", "fraction", 0.8, 0.000001), InputSpec("eta_discharge", "Eficiencia de descarga", "fraction", 0.94, 0.000001), InputSpec("nominal_voltage_v", "Voltaje nominal", "V", 28.0, 0.0001)], calc_battery_capacity_from_energy, [r"C_{Wh}=E/(DOD\eta_{dis})"]),
        CalculationMethod("Electrical Power", "Capacidad de baterías en Ah", "Desde Wh y voltaje", "Convierte Wh a Ah.", [InputSpec("capacity_wh", "Capacidad", "Wh", 2000.0, 0.0001), InputSpec("nominal_voltage_v", "Voltaje nominal", "V", 28.0, 0.0001)], calc_capacity_ah, [r"C_{Ah}=C_{Wh}/V"]),
        CalculationMethod("Electrical Power", "Número de baterías", "Desde capacidad requerida y capacidad unitaria", "Calcula número entero de baterías.", [InputSpec("required_capacity", "Capacidad requerida", "Wh o Ah", 2000.0, 0.0001), InputSpec("unit_capacity", "Capacidad de una batería", "misma unidad", 500.0, 0.0001), InputSpec("mass_per_battery_kg", "Masa por batería opcional", "kg", 0.0, 0.0)], calc_number_batteries, [r"N=\lceil C_{req}/C_{unit}\rceil"]),
        CalculationMethod("Electrical Power", "Energía generada durante iluminación", "Curva P(t)", "Integra generación durante iluminación.", [InputSpec("curve_df", "Curva de generación", "CSV/manual", kind="csv_manual")], calc_energy_from_curve, [r"E=\int P(t)dt"]),
        CalculationMethod("Electrical Power", "Balance energético por órbita", "Energías directas", "Evalúa margen de energía por órbita.", [InputSpec("e_generated_wh", "Energía generada", "Wh", 2000.0, 0.0), InputSpec("e_required_wh", "Energía requerida", "Wh", 1800.0, 0.0), InputSpec("e_recharge_wh", "Energía de recarga", "Wh", 0.0, 0.0), InputSpec("losses_wh", "Pérdidas", "Wh", 0.0, 0.0)], calc_energy_balance_direct, [r"E_{gen}\ge E_{req}+E_{recharge}+E_{loss}"]),
        CalculationMethod("Electrical Power", "Potencia EOL considerando degradación", "Ecuación completa de panel", "Igual que potencia de arreglo con vida de misión > 0.", [InputSpec("area_m2", "Área del arreglo solar", "m^2", 1.0, 0.0001)] + sa_common, calc_sa_power, [r"P_{EOL}=P_{BOL}(1-\beta)^T"]),
        CalculationMethod("Electrical Power", "Degradación por temperatura", "Factor térmico", "Calcula el factor [1-gamma(T_op-T_ref)].", [InputSpec("gamma_t_per_c", "Coef. degradación térmica γ_T", "1/°C", 0.005, 0.0), InputSpec("t_op_c", "Temperatura de operación", "°C", 42.0), InputSpec("t_ref_c", "Temperatura de referencia", "°C", 28.0)], calc_degradation_temperature, [r"f_T=1-\gamma_T(T_{op}-T_{ref})"]),
        CalculationMethod("Electrical Power", "Degradación anual", "Factor de vida", "Calcula el factor (1-beta)^T.", [InputSpec("annual_degradation", "Degradación anual β", "fraction/year", 0.061, 0.0), InputSpec("mission_life_years", "Vida de misión", "years", 5.5, 0.0)], calc_degradation_annual, [r"f_{life}=(1-\beta)^T"]),
        CalculationMethod("Electrical Power", "Curva de generación eléctrica", "Curva P(t)", "Integra y grafica curva de generación.", [InputSpec("curve_df", "Curva de generación", "CSV/manual", kind="csv_manual")], calc_energy_from_curve, [r"E=\int P(t)dt"]),
        CalculationMethod("Electrical Power", "Curva de energía requerida", "Curva P(t)", "Integra y grafica curva de carga.", [InputSpec("curve_df", "Curva de carga", "CSV/manual", kind="csv_manual")], calc_energy_from_curve, [r"E=\int P(t)dt"]),
    ]

    return methods


REGISTRY = build_registry()


def get_systems() -> list[str]:
    return sorted(set(method.system for method in REGISTRY))


def get_targets(system: str) -> list[str]:
    return sorted(set(method.target for method in REGISTRY if method.system == system))


def get_methods(system: str, target: str) -> list[CalculationMethod]:
    return [method for method in REGISTRY if method.system == system and method.target == target]
