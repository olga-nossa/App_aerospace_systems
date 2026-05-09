"""Streamlit app for preliminary sizing of spacecraft communications and EPS subsystems.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from modules.equation_registry import CalculationMethod, InputSpec, get_methods, get_systems, get_targets
from modules.electrical_power import cumulative_energy_curve, read_power_curve_csv
from modules.units import (
    dbm_to_dbw,
    dbm_to_w,
    dbw_to_dbm,
    dbw_to_w,
    distance_to_m,
    frequency_to_hz,
    power_to_w,
    time_to_hours,
    time_to_seconds,
    w_to_dbm,
    w_to_dbw,
)
from modules.validation import check_required

APP_DIR = Path(__file__).resolve().parent


st.set_page_config(
    page_title="Space Subsystem Sizing Tool",
    page_icon="🛰️",
    layout="wide",
)


# ---------------------------- Styling ----------------------------
st.markdown(
    """
    <style>
    .small-note {font-size: 0.88rem; color: #6b7280;}
    .result-box {padding: 1rem; border: 1px solid #e5e7eb; border-radius: 0.75rem; background: #f9fafb;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------- Sidebar ----------------------------
def render_sidebar() -> None:
    """Render unit conversion tools and global display options."""
    st.sidebar.title("Configuration")
    st.sidebar.caption("All calculations are performed internally in SI units unless the method explicitly uses dB, dBW, Wh, or Ah.")

    st.sidebar.subheader("Quick unit converters")

    with st.sidebar.expander("Frequency → Hz", expanded=False):
        val = st.number_input("Frequency value", value=12.0, key="conv_freq_val")
        unit = st.selectbox("Frequency unit", ["Hz", "kHz", "MHz", "GHz"], index=3, key="conv_freq_unit")
        st.code(f"{frequency_to_hz(val, unit):.8g} Hz")

    with st.sidebar.expander("Distance → m", expanded=False):
        val = st.number_input("Distance value", value=40000.0, key="conv_dist_val")
        unit = st.selectbox("Distance unit", ["m", "km", "AU"], index=1, key="conv_dist_unit")
        st.code(f"{distance_to_m(val, unit):.8g} m")

    with st.sidebar.expander("Power W / dBW / dBm", expanded=False):
        val = st.number_input("Power value", value=10.0, key="conv_power_val")
        unit = st.selectbox("Power unit", ["W", "kW", "dBW", "dBm"], key="conv_power_unit")
        try:
            p_w = power_to_w(val, unit)
            st.code(f"{p_w:.8g} W\n{w_to_dbw(p_w):.4f} dBW\n{w_to_dbm(p_w):.4f} dBm")
        except ValueError as exc:
            st.warning(str(exc))

    with st.sidebar.expander("Time conversion", expanded=False):
        val = st.number_input("Time value", value=72.0, key="conv_time_val")
        unit = st.selectbox("Time unit", ["s", "min", "h"], index=1, key="conv_time_unit")
        st.code(f"{time_to_seconds(val, unit):.8g} s\n{time_to_hours(val, unit):.8g} h")

    st.sidebar.divider()
    show_equations = st.sidebar.checkbox("Show equations in results", value=True)
    st.session_state["show_equations"] = show_equations


# ---------------------------- Input rendering ----------------------------
def should_render_input(spec: InputSpec, current_values: dict) -> bool:
    """Hide inactive fields for select-driven alternatives."""
    if spec.key == "gain_db" and current_values.get("gain_input") != "dB":
        return False
    if spec.key == "gain_linear" and current_values.get("gain_input") != "linear":
        return False
    if spec.key == "pr_dbw" and current_values.get("power_input") != "dBW":
        return False
    if spec.key == "pr_w" and current_values.get("power_input") != "W":
        return False
    if spec.key == "noise_figure_db" and current_values.get("noise_figure_input") != "dB":
        return False
    if spec.key == "noise_figure_linear" and current_values.get("noise_figure_input") != "linear":
        return False
    return True


def render_curve_input(spec: InputSpec, form_key: str) -> pd.DataFrame | None:
    """Render CSV/manual curve input and return DataFrame if available."""
    st.markdown(f"**{spec.label}** `{spec.unit}`")
    st.caption("Use columns exactly named `time_h,power_W`. Time must be in hours and power in W.")

    mode = st.radio("Curve input mode", ["Upload CSV", "Manual table", "Example curve"], horizontal=True, key=f"{form_key}_{spec.key}_mode")
    df = None

    if mode == "Upload CSV":
        uploaded = st.file_uploader("Upload CSV", type=["csv"], key=f"{form_key}_{spec.key}_upload")
        if uploaded is not None:
            try:
                df = read_power_curve_csv(uploaded)
            except Exception as exc:  # noqa: BLE001 - show clear UI error
                st.error(str(exc))
    elif mode == "Manual table":
        default_df = pd.DataFrame({"time_h": [0, 0.5, 1.0, 1.5], "power_W": [100, 100, 100, 100]})
        edited = st.data_editor(default_df, num_rows="dynamic", key=f"{form_key}_{spec.key}_editor")
        try:
            buffer = io.StringIO()
            edited.to_csv(buffer, index=False)
            buffer.seek(0)
            df = read_power_curve_csv(buffer)
        except Exception as exc:  # noqa: BLE001
            st.error(str(exc))
    else:
        example_path = APP_DIR / "data" / "examples" / "eps_generation_curve.csv"
        if example_path.exists():
            df = read_power_curve_csv(example_path)
        else:
            df = pd.DataFrame({"time_h": [0, 1, 2], "power_W": [100, 100, 100]})

    if df is not None:
        st.dataframe(df, use_container_width=True)
    return df


def render_inputs(method: CalculationMethod) -> dict:
    """Render Streamlit inputs from method dependencies."""
    values: dict = {}
    form_key = f"{method.system}_{method.target}_{method.name}".replace(" ", "_")

    # First pass for select inputs, so conditional fields can be hidden.
    for spec in method.inputs:
        if spec.kind == "select":
            default_index = spec.options.index(spec.default) if spec.default in spec.options else 0
            values[spec.key] = st.selectbox(spec.label, spec.options, index=default_index, help=spec.help, key=f"{form_key}_{spec.key}")

    # Second pass for all other inputs.
    for spec in method.inputs:
        if spec.kind == "select":
            continue
        if not should_render_input(spec, values):
            continue
        if spec.kind == "csv_manual":
            values[spec.key] = render_curve_input(spec, form_key)
            continue

        label = f"{spec.label}"
        if spec.unit:
            label += f" [{spec.unit}]"
        kwargs = {"value": spec.default if spec.default is not None else 0.0, "help": spec.help, "key": f"{form_key}_{spec.key}"}
        if spec.min_value is not None:
            kwargs["min_value"] = spec.min_value
        values[spec.key] = st.number_input(label, **kwargs)

    return values


# ---------------------------- Result rendering ----------------------------
def render_curve_plots(df: pd.DataFrame) -> None:
    """Show power and cumulative energy plots for a curve input."""
    time = df["time_h"].to_numpy(dtype=float)
    power = df["power_W"].to_numpy(dtype=float)
    energy = cumulative_energy_curve(time, power)

    fig1, ax1 = plt.subplots()
    ax1.plot(time, power, marker="o")
    ax1.set_xlabel("Time [h]")
    ax1.set_ylabel("Power [W]")
    ax1.set_title("Power curve")
    ax1.grid(True, alpha=0.3)
    st.pyplot(fig1)

    fig2, ax2 = plt.subplots()
    ax2.plot(time, energy, marker="o")
    ax2.set_xlabel("Time [h]")
    ax2.set_ylabel("Cumulative energy [Wh]")
    ax2.set_title("Cumulative energy")
    ax2.grid(True, alpha=0.3)
    st.pyplot(fig2)


def render_result(result: dict, input_values: dict) -> None:
    """Render result, intermediate variables, equations and warnings."""
    st.success("Datos suficientes para calcular.")

    value = result["value"]
    unit = result["unit"]
    if isinstance(value, (int, np.integer)):
        formatted = f"{value:d}"
    else:
        formatted = f"{float(value):.8g}"
    st.metric("Resultado principal", f"{formatted} {unit}")

    if result.get("warnings"):
        for warning in result["warnings"]:
            st.warning(warning)

    intermediates = result.get("intermediates", {})
    if intermediates:
        rows = []
        for key, val in intermediates.items():
            if isinstance(val, bool):
                display = str(val)
            elif isinstance(val, (int, float, np.floating, np.integer)):
                display = f"{float(val):.8g}"
            else:
                display = str(val)
            rows.append({"Variable": key, "Value": display})
        st.subheader("Variables intermedias")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    if st.session_state.get("show_equations", True):
        st.subheader("Ecuaciones usadas")
        for eq in result.get("equations", []):
            st.latex(eq)

    for val in input_values.values():
        if isinstance(val, pd.DataFrame):
            st.subheader("Curvas")
            render_curve_plots(val)
            break


# ---------------------------- Main app ----------------------------
def main() -> None:
    render_sidebar()

    st.title("🛰️ Space Subsystem Preliminary Sizing Tool")
    st.markdown(
        """
        Tool for preliminary sizing of **satellite communications** and **electrical power subsystem (EPS)** variables.
        Select a subsystem and a target variable. The app displays only the required inputs for the selected calculation route.
        """
    )
    st.info("No hidden assumptions are used. Default values are shown explicitly and can be modified before calculation.")

    col1, col2 = st.columns([1, 1])
    with col1:
        system = st.selectbox("Subsystem", get_systems())
    with col2:
        target = st.selectbox("Target variable", get_targets(system))

    methods = get_methods(system, target)
    if not methods:
        st.error("La variable no puede calcularse de forma única con las ecuaciones disponibles.")
        return

    method_names = [m.name for m in methods]
    method_index = 0
    selected_name = st.selectbox("Calculation method", method_names, index=method_index)
    method = next(m for m in methods if m.name == selected_name)
    st.caption(method.description)

    with st.form("calculation_form"):
        st.subheader("Required inputs")
        input_values = render_inputs(method)
        submitted = st.form_submit_button("Calculate")

    if submitted:
        missing = check_required(input_values, [spec.key for spec in method.inputs if should_render_input(spec, input_values)])
        if missing:
            st.error("Faltan los siguientes datos: " + ", ".join(missing))
            st.warning("La variable no puede calcularse de forma única con las ecuaciones disponibles.")
            return
        try:
            result = method.compute(input_values)
        except Exception as exc:  # noqa: BLE001 - Streamlit should show clear user-facing messages
            st.error("La variable no puede calcularse de forma única con los datos ingresados.")
            st.error(str(exc))
            return

        st.divider()
        st.subheader("Results")
        render_result(result, input_values)

    with st.expander("Available examples"):
        st.markdown(
            """
            - Communications: 4K video compression to a target data rate.
            - Communications: link budget with antenna diameters.
            - EPS: GEO eclipse battery sizing.
            - EPS: solar array power and area with thermal/annual degradation.
            - EPS: upload or edit `time_h,power_W` curves for numerical integration.
            """
        )


if __name__ == "__main__":
    main()
