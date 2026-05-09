import math

from modules.communications import wavelength, data_rate_video, free_space_loss_db, required_pr_dbw_for_ebn0
from modules.electrical_power import solar_flux, eclipse_energy_constant_load, battery_capacity_wh, solar_array_power_required_constant_load
from modules.units import dbw_to_w, w_to_dbw


def test_wavelength_12ghz():
    assert math.isclose(wavelength(12e9), 0.0249827048, rel_tol=1e-6)


def test_video_rate_4k():
    assert data_rate_video(3840, 2160, 30, 24) == 5_971_968_000


def test_dbw_round_trip():
    assert math.isclose(dbw_to_w(w_to_dbw(22.0)), 22.0, rel_tol=1e-12)


def test_solar_flux_1au():
    assert solar_flux(1.0) == 1368.0


def test_eclipse_energy_and_battery_capacity():
    e = eclipse_energy_constant_load(1500, 1.2)
    assert e == 1800
    c = battery_capacity_wh(e, 0.8, 0.94)
    assert math.isclose(c, 2393.617021, rel_tol=1e-6)


def test_required_sa_power():
    psa = solar_array_power_required_constant_load(1500, 22.8, 1.2, 0.94, 0.92)
    assert psa > 1500
