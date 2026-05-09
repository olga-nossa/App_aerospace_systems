"""Validation helpers with clear error messages for the Streamlit app."""

from __future__ import annotations


def require_positive(value: float, name: str) -> None:
    """Raise ValueError if value is not strictly positive."""
    if value is None or value <= 0:
        raise ValueError(f"{name} must be greater than zero.")


def require_non_negative(value: float, name: str) -> None:
    """Raise ValueError if value is negative."""
    if value is None or value < 0:
        raise ValueError(f"{name} must be greater than or equal to zero.")


def require_fraction(value: float, name: str, allow_zero: bool = True) -> None:
    """Validate a fraction in [0, 1] or (0, 1]."""
    lower_ok = value >= 0 if allow_zero else value > 0
    if value is None or not lower_ok or value > 1:
        interval = "[0, 1]" if allow_zero else "(0, 1]"
        raise ValueError(f"{name} must be a fraction in {interval}.")


def require_angle_cosine_valid(cos_theta: float, name: str = "cos(theta)") -> None:
    """Validate that the cosine term is physically useful for generation."""
    if cos_theta <= 0:
        raise ValueError(f"{name} must be positive. The panel is not generating useful power for this incidence angle.")


def check_required(data: dict, required: list[str]) -> list[str]:
    """Return a list of missing required keys."""
    return [key for key in required if key not in data or data[key] is None]
