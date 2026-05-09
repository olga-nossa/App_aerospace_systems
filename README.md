# Space Subsystem Preliminary Sizing Tool

Streamlit application for preliminary sizing of two spacecraft subsystems:

1. Communications subsystem.
2. Electrical Power Subsystem (EPS), including solar arrays and batteries.

The app is intentionally equation-driven. The user first selects a subsystem, then selects the target variable, and finally selects a calculation method when several routes are possible. The interface displays only the inputs required by the selected route.

## Basis of the equations

The implementation follows the equations and criteria requested from the uploaded class files:

- `Comunicaciones II.pptx`
- `Sistemas Eléctricos.pptx`

No hidden assumptions are used. Default values are visible in the UI and can be modified.

## Project structure

```text
space_sizing_tool/
├── app.py
├── modules/
│   ├── __init__.py
│   ├── communications.py
│   ├── electrical_power.py
│   ├── equation_registry.py
│   ├── units.py
│   └── validation.py
├── data/
│   └── examples/
│       ├── communications_examples.csv
│       ├── eps_generation_curve.csv
│       └── eps_load_curve.csv
├── tests/
│   └── test_basic_calculations.py
├── requirements.txt
└── README.md
```

## Installation and execution

From the project folder:

```bash
pip install -r requirements.txt
streamlit run app.py
```

To run the basic numerical tests:

```bash
pytest
```

## Implemented communications equations

| Variable / route | Equation |
|---|---|
| Wavelength | `lambda = c/f` |
| Video data rate | `R_raw = width*height*fps*bits_per_pixel` |
| Compressed data rate | `R = R_raw/compression_ratio` |
| Image data rate by transmission time | `R = width*height*bits_per_pixel/transmission_time` |
| Circular antenna directivity | `Gd = (pi*D/lambda)^2` |
| Power gain | `G = eta*Gd` |
| dB conversion | `X_dB = 10*log10(X)` |
| Free-space loss | `L_fs_dB = 20*log10(4*pi*S/lambda)` |
| Link budget | `Pr_dBW = Pt_dBW + Gt_dB + Gr_dB - L_line_t_dB - L_line_r_dB - L_atm_dB - L_fs_dB - margin_dB` |
| Eb/N0 | `EbN0 = Pr/(R*kB*Ts)` |
| Eb/N0 in dB | `EbN0_dB = Pr_dBW - 10log10(R) - 10log10(kB*Ts)` |
| Equivalent noise temperature | `Teff = T0*(F - 1)` |
| Atmospheric loss with supplied coefficient | `L_atm = alpha*path_length` |

### Communications targets in the UI

- Data rate required.
- Wavelength.
- Free-space loss.
- Antenna directivity.
- Antenna power gain.
- Antenna diameter.
- Received power.
- Required transmit power.
- Eb/N0.
- Equivalent noise temperature.
- Atmospheric losses with user-supplied attenuation coefficient.
- Compression required for a target data rate.

## Implemented electrical power equations

| Variable / route | Equation |
|---|---|
| Solar flux | `F = Fs/r_AU^2`, with `Fs = 1368 W/m²` at 1 AU |
| Solar array power | `P = F*A*fp*eta*(1-delta_loss)*(1-gamma_T*(T_op-T_ref))*cos(theta)*(1-beta)^T_mission` |
| Required solar array area | Rearranged from the solar array power equation |
| Eclipse energy | `E_eclipse = P_load*T_eclipse` |
| Curve energy | `E = integral(P(t)dt)` using `numpy.trapezoid` |
| Battery capacity in Wh | `C_Wh = E_eclipse/(DOD*eta_discharge)` |
| Battery capacity in Ah | `C_Ah = C_Wh/V_nominal` |
| Solar array power required | `P_SA = [P_load*T_sun/H + P_load*T_eclipse/(H*h)]/T_sun` |
| Number of batteries | `N_batt = ceil(C_required/C_batt_unit)` |
| Energy balance | `E_generated >= E_required + E_recharge + losses` |

### Note about solar flux convention

The app default is the physically standard inverse-square convention:

```text
F = Fs/r_AU^2
```

The uploaded slide writes the distance relation as `F = Fs(R/RE)^2`. Because that notation depends on how the ratio is defined, the app includes a selectable option called `slides_ratio` for that exact convention. The selected convention is always shown in the input form.

## CSV curve format

For generation or load curves, use CSV files with these exact columns:

```csv
time_h,power_W
0.0,0
0.5,100
1.0,100
```

The app integrates `power_W` over `time_h`, producing energy in Wh. It also plots:

- Power curve.
- Cumulative energy curve.

## Example use cases

### 1. Communications: required compression for 4K video

Select:

- Subsystem: `Communications`
- Target variable: `Compresión requerida`
- Method: `Desde video crudo y tasa objetivo`

Inputs:

- Width: `3840 px`
- Height: `2160 px`
- FPS: `30`
- Bits per pixel: `24`
- Target rate: `6e6 bit/s`

Expected result: compression ratio close to `995.33`.

### 2. Communications: received power from antenna diameters

Select:

- Subsystem: `Communications`
- Target variable: `Potencia recibida`
- Method: `Link budget con diámetros de antena`

The app computes wavelength, antenna gains, free-space loss, and received power.

### 3. EPS: GEO eclipse battery sizing

Select:

- Subsystem: `Electrical Power`
- Target variable: `Capacidad de baterías en Wh`
- Method: `Desde carga constante en eclipse`

Example inputs:

- Load power: `1500 W`
- Eclipse time: `1.2 h`
- DOD: `0.8`
- Discharge efficiency: `0.94`
- Nominal voltage: `28 V`

The app returns required battery capacity in Wh and Ah.

### 4. EPS: solar array area

Select:

- Subsystem: `Electrical Power`
- Target variable: `Área del arreglo solar`
- Method: `Desde potencia requerida`

The app computes the required area using flux, packing factor, cell efficiency, losses, thermal degradation, incidence angle, annual degradation, and mission life.

## Extending the app

To add a new equation:

1. Add a pure function in `modules/communications.py` or `modules/electrical_power.py`.
2. Add input validation in that function.
3. Add a calculation wrapper in `modules/equation_registry.py`.
4. Register a new `CalculationMethod` with its target, method name, inputs, compute function, and LaTeX equation.
5. Add a basic test in `tests/test_basic_calculations.py`.

