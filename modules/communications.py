"""Pure equations for preliminary satellite communications sizing.

The implemented equations follow the formulas requested by the user and the uploaded
class slides on communications: digital data rate, antenna gain, free-space loss,
link budget, and Eb/N0.

All functions use SI units unless the name explicitly contains dB or dBW.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .units import db_to_linear, linear_to_db, dbw_to_w, w_to_dbw
from .validation import require_fraction, require_non_negative, require_positive

C_LIGHT = 299_792_458.0  # m/s
KB = 1.380649e-23  # J/K
T0_REF = 290.0  # K


@dataclass
class CommResult:
    """Container for communication calculation results."""

    value: float
    unit: str
    intermediates: dict[str, float]
    equations: list[str]
    warnings: list[str]


def wavelength(frequency_hz: float) -> float:
    """Return wavelength in m from frequency in Hz using lambda = c / f."""
    require_positive(frequency_hz, "frequency_hz")
    return C_LIGHT / frequency_hz


def data_rate_video(width_px: float, height_px: float, fps: float, bits_per_pixel: float, compression_ratio: float = 1.0) -> float:
    """Return compressed video data rate in bit/s.

    R_raw = width * height * fps * bits_per_pixel
    R = R_raw / compression_ratio
    """
    for value, name in [
        (width_px, "width_px"),
        (height_px, "height_px"),
        (fps, "fps"),
        (bits_per_pixel, "bits_per_pixel"),
        (compression_ratio, "compression_ratio"),
    ]:
        require_positive(value, name)
    return width_px * height_px * fps * bits_per_pixel / compression_ratio


def raw_data_rate_video(width_px: float, height_px: float, fps: float, bits_per_pixel: float) -> float:
    """Return uncompressed video data rate in bit/s."""
    return data_rate_video(width_px, height_px, fps, bits_per_pixel, compression_ratio=1.0)


def data_rate_image_by_time(width_px: float, height_px: float, bits_per_pixel: float, transmission_time_s: float, compression_ratio: float = 1.0) -> float:
    """Return image data rate in bit/s for one image transmitted over a given time.

    R = width * height * bits_per_pixel / (transmission_time * compression_ratio)
    """
    for value, name in [
        (width_px, "width_px"),
        (height_px, "height_px"),
        (bits_per_pixel, "bits_per_pixel"),
        (transmission_time_s, "transmission_time_s"),
        (compression_ratio, "compression_ratio"),
    ]:
        require_positive(value, name)
    return width_px * height_px * bits_per_pixel / transmission_time_s / compression_ratio


def data_rate_image_by_frequency(width_px: float, height_px: float, bits_per_pixel: float, images_per_second: float, compression_ratio: float = 1.0) -> float:
    """Return image data rate in bit/s for a number of images per second."""
    for value, name in [
        (width_px, "width_px"),
        (height_px, "height_px"),
        (bits_per_pixel, "bits_per_pixel"),
        (images_per_second, "images_per_second"),
        (compression_ratio, "compression_ratio"),
    ]:
        require_positive(value, name)
    return width_px * height_px * bits_per_pixel * images_per_second / compression_ratio


def compression_required(raw_rate_bps: float, target_rate_bps: float) -> float:
    """Return compression ratio needed to reduce raw_rate to target_rate.

    compression_ratio = R_raw / R_target
    """
    require_positive(raw_rate_bps, "raw_rate_bps")
    require_positive(target_rate_bps, "target_rate_bps")
    return raw_rate_bps / target_rate_bps


def directivity_circular(diameter_m: float, wavelength_m: float) -> float:
    """Return directivity for a circular antenna: Gd = (pi D / lambda)^2."""
    require_positive(diameter_m, "diameter_m")
    require_positive(wavelength_m, "wavelength_m")
    return (math.pi * diameter_m / wavelength_m) ** 2


def diameter_from_directivity(gd_linear: float, wavelength_m: float) -> float:
    """Return circular antenna diameter in m from directivity and wavelength."""
    require_positive(gd_linear, "gd_linear")
    require_positive(wavelength_m, "wavelength_m")
    return wavelength_m * math.sqrt(gd_linear) / math.pi


def gain_power(eta: float, gd_linear: float) -> float:
    """Return antenna power gain from aperture efficiency and directivity: G = eta*Gd."""
    require_fraction(eta, "eta", allow_zero=False)
    require_positive(gd_linear, "gd_linear")
    return eta * gd_linear


def directivity_from_gain(g_linear: float, eta: float) -> float:
    """Return directivity from power gain and efficiency: Gd = G/eta."""
    require_positive(g_linear, "g_linear")
    require_fraction(eta, "eta", allow_zero=False)
    return g_linear / eta


def free_space_loss_db(distance_m: float, wavelength_m: float) -> float:
    """Return free-space path loss in dB: Lfs = 20 log10(4*pi*S/lambda)."""
    require_positive(distance_m, "distance_m")
    require_positive(wavelength_m, "wavelength_m")
    return 20.0 * math.log10(4.0 * math.pi * distance_m / wavelength_m)


def link_budget_pr_dbw(
    pt_dbw: float,
    gt_db: float,
    gr_db: float,
    l_line_t_db: float,
    l_line_r_db: float,
    l_atm_db: float,
    l_fs_db: float,
    margin_db: float = 0.0,
) -> float:
    """Return received power in dBW using a link budget.

    Pr_dBW = Pt_dBW + Gt_dB + Gr_dB - L_line_t_dB - L_line_r_dB
             - L_atm_dB - L_fs_dB - margin_dB
    """
    for value, name in [
        (l_line_t_db, "l_line_t_db"),
        (l_line_r_db, "l_line_r_db"),
        (l_atm_db, "l_atm_db"),
        (l_fs_db, "l_fs_db"),
        (margin_db, "margin_db"),
    ]:
        require_non_negative(value, name)
    return pt_dbw + gt_db + gr_db - l_line_t_db - l_line_r_db - l_atm_db - l_fs_db - margin_db


def required_tx_power_dbw(
    pr_required_dbw: float,
    gt_db: float,
    gr_db: float,
    l_line_t_db: float,
    l_line_r_db: float,
    l_atm_db: float,
    l_fs_db: float,
    margin_db: float = 0.0,
) -> float:
    """Return required transmit power in dBW from required received power and losses."""
    for value, name in [
        (l_line_t_db, "l_line_t_db"),
        (l_line_r_db, "l_line_r_db"),
        (l_atm_db, "l_atm_db"),
        (l_fs_db, "l_fs_db"),
        (margin_db, "margin_db"),
    ]:
        require_non_negative(value, name)
    return pr_required_dbw - gt_db - gr_db + l_line_t_db + l_line_r_db + l_atm_db + l_fs_db + margin_db


def ebn0_linear(pr_w: float, data_rate_bps: float, system_noise_temp_k: float) -> float:
    """Return Eb/N0 as a linear ratio: Eb/N0 = Pr / (R*kB*Ts)."""
    require_positive(pr_w, "pr_w")
    require_positive(data_rate_bps, "data_rate_bps")
    require_positive(system_noise_temp_k, "system_noise_temp_k")
    return pr_w / (data_rate_bps * KB * system_noise_temp_k)


def ebn0_db_from_pr_dbw(pr_dbw: float, data_rate_bps: float, system_noise_temp_k: float) -> float:
    """Return Eb/N0 in dB from received power in dBW.

    EbN0_dB = Pr_dBW - 10log10(R) - 10log10(kB*Ts)
    """
    require_positive(data_rate_bps, "data_rate_bps")
    require_positive(system_noise_temp_k, "system_noise_temp_k")
    return pr_dbw - 10.0 * math.log10(data_rate_bps) - 10.0 * math.log10(KB * system_noise_temp_k)


def required_pr_dbw_for_ebn0(ebn0_required_db: float, data_rate_bps: float, system_noise_temp_k: float) -> float:
    """Return required received power in dBW to satisfy a target Eb/N0."""
    require_positive(data_rate_bps, "data_rate_bps")
    require_positive(system_noise_temp_k, "system_noise_temp_k")
    return ebn0_required_db + 10.0 * math.log10(data_rate_bps) + 10.0 * math.log10(KB * system_noise_temp_k)


def noise_figure_from_teff(teff_k: float, t0_k: float = T0_REF) -> float:
    """Return receiver noise figure F from effective noise temperature: F = 1 + Teff/T0."""
    require_non_negative(teff_k, "teff_k")
    require_positive(t0_k, "t0_k")
    return 1.0 + teff_k / t0_k


def teff_from_noise_figure(noise_figure_linear: float, t0_k: float = T0_REF) -> float:
    """Return effective noise temperature in K: Teff = T0*(F - 1)."""
    if noise_figure_linear < 1.0:
        raise ValueError("Noise figure must be >= 1 for a passive/real receiver.")
    require_positive(t0_k, "t0_k")
    return t0_k * (noise_figure_linear - 1.0)


def atmospheric_loss_from_specific_attenuation(alpha_db_per_km: float, path_length_km: float) -> float:
    """Return atmospheric loss in dB from a supplied attenuation coefficient.

    The slides state rain/snow attenuation through a coefficient alpha in dB/km.
    This function does not assume hidden weather coefficients; the user supplies alpha.
    """
    require_non_negative(alpha_db_per_km, "alpha_db_per_km")
    require_non_negative(path_length_km, "path_length_km")
    return alpha_db_per_km * path_length_km


def received_power_from_link_with_diameters(
    pt_w: float,
    frequency_hz: float,
    distance_m: float,
    dt_m: float,
    dr_m: float,
    eta_t: float,
    eta_r: float,
    l_line_t_db: float,
    l_line_r_db: float,
    l_atm_db: float,
    margin_db: float = 0.0,
) -> CommResult:
    """Compute received power using antenna diameters and efficiencies."""
    lam = wavelength(frequency_hz)
    gd_t = directivity_circular(dt_m, lam)
    gd_r = directivity_circular(dr_m, lam)
    gt = gain_power(eta_t, gd_t)
    gr = gain_power(eta_r, gd_r)
    lfs = free_space_loss_db(distance_m, lam)
    pr_dbw = link_budget_pr_dbw(
        w_to_dbw(pt_w), linear_to_db(gt), linear_to_db(gr), l_line_t_db, l_line_r_db, l_atm_db, lfs, margin_db
    )
    warnings = []
    if pr_dbw < -180:
        warnings.append("Received power is extremely low; check distance, gains, losses, and units.")
    return CommResult(
        value=dbw_to_w(pr_dbw),
        unit="W",
        intermediates={
            "lambda_m": lam,
            "Gt_linear": gt,
            "Gt_dB": linear_to_db(gt),
            "Gr_linear": gr,
            "Gr_dB": linear_to_db(gr),
            "L_fs_dB": lfs,
            "Pr_dBW": pr_dbw,
            "Pr_dBm": pr_dbw + 30.0,
        },
        equations=[
            r"\lambda=\frac{c}{f}",
            r"G_d=\left(\frac{\pi D}{\lambda}\right)^2",
            r"G=\eta G_d",
            r"L_{fs,dB}=20\log_{10}\left(\frac{4\pi S}{\lambda}\right)",
            r"P_{r,dBW}=P_{t,dBW}+G_{t,dB}+G_{r,dB}-L_{l,t}-L_{l,r}-L_{atm}-L_{fs}-M",
        ],
        warnings=warnings,
    )
