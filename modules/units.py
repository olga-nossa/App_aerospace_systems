"""Unit conversion utilities for preliminary spacecraft subsystem sizing.

All internal calculations use SI units unless explicitly stated otherwise:
- distance: m
- frequency: Hz
- power: W or dBW depending on function name
- time: s for communications, h for EPS energy integration where noted
- energy: Wh for EPS storage calculations
"""

from __future__ import annotations

import math


def linear_to_db(value: float) -> float:
    """Convert a positive linear ratio to dB using 10 log10(x)."""
    if value <= 0:
        raise ValueError("The linear value must be positive to convert to dB.")
    return 10.0 * math.log10(value)


def db_to_linear(value_db: float) -> float:
    """Convert dB to a linear ratio using 10^(dB/10)."""
    return 10.0 ** (value_db / 10.0)


def w_to_dbw(power_w: float) -> float:
    """Convert power in W to dBW."""
    if power_w <= 0:
        raise ValueError("Power in W must be positive to convert to dBW.")
    return 10.0 * math.log10(power_w)


def dbw_to_w(power_dbw: float) -> float:
    """Convert power in dBW to W."""
    return 10.0 ** (power_dbw / 10.0)


def w_to_dbm(power_w: float) -> float:
    """Convert power in W to dBm."""
    if power_w <= 0:
        raise ValueError("Power in W must be positive to convert to dBm.")
    return 10.0 * math.log10(power_w / 1e-3)


def dbm_to_w(power_dbm: float) -> float:
    """Convert power in dBm to W."""
    return 1e-3 * 10.0 ** (power_dbm / 10.0)


def dbw_to_dbm(power_dbw: float) -> float:
    """Convert dBW to dBm."""
    return power_dbw + 30.0


def dbm_to_dbw(power_dbm: float) -> float:
    """Convert dBm to dBW."""
    return power_dbm - 30.0


def frequency_to_hz(value: float, unit: str) -> float:
    """Convert frequency to Hz. Supported units: Hz, kHz, MHz, GHz."""
    factors = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9}
    return value * factors[unit]


def distance_to_m(value: float, unit: str) -> float:
    """Convert distance to m. Supported units: m, km, AU."""
    factors = {"m": 1.0, "km": 1e3, "AU": 149_597_870_700.0}
    return value * factors[unit]


def diameter_to_m(value: float, unit: str) -> float:
    """Convert diameter or length to m. Supported units: m, cm, mm, ft."""
    factors = {"m": 1.0, "cm": 1e-2, "mm": 1e-3, "ft": 0.3048}
    return value * factors[unit]


def area_to_m2(value: float, unit: str) -> float:
    """Convert area to m^2. Supported units: m^2, cm^2, ft^2."""
    factors = {"m^2": 1.0, "cm^2": 1e-4, "ft^2": 0.09290304}
    return value * factors[unit]


def time_to_seconds(value: float, unit: str) -> float:
    """Convert time to seconds. Supported units: s, min, h."""
    factors = {"s": 1.0, "min": 60.0, "h": 3600.0}
    return value * factors[unit]


def time_to_hours(value: float, unit: str) -> float:
    """Convert time to hours. Supported units: s, min, h."""
    factors = {"s": 1.0 / 3600.0, "min": 1.0 / 60.0, "h": 1.0}
    return value * factors[unit]


def power_to_w(value: float, unit: str) -> float:
    """Convert power to W. Supported units: W, kW, dBW, dBm."""
    if unit == "W":
        return value
    if unit == "kW":
        return value * 1e3
    if unit == "dBW":
        return dbw_to_w(value)
    if unit == "dBm":
        return dbm_to_w(value)
    raise ValueError(f"Unsupported power unit: {unit}")


def energy_to_wh(value: float, unit: str) -> float:
    """Convert energy to Wh. Supported units: Wh, kWh, J."""
    if unit == "Wh":
        return value
    if unit == "kWh":
        return value * 1e3
    if unit == "J":
        return value / 3600.0
    raise ValueError(f"Unsupported energy unit: {unit}")


def wh_to_ah(energy_wh: float, voltage_v: float) -> float:
    """Convert Wh to Ah using Ah = Wh / V."""
    if voltage_v <= 0:
        raise ValueError("Voltage must be positive.")
    return energy_wh / voltage_v


def ah_to_wh(capacity_ah: float, voltage_v: float) -> float:
    """Convert Ah to Wh using Wh = Ah * V."""
    if voltage_v <= 0:
        raise ValueError("Voltage must be positive.")
    return capacity_ah * voltage_v


def percent_to_fraction(value_percent: float) -> float:
    """Convert a percentage value to a fraction."""
    return value_percent / 100.0


def fraction_to_percent(value_fraction: float) -> float:
    """Convert a fraction to percentage."""
    return value_fraction * 100.0
