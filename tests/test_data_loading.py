import numpy as np
import pandas as pd
import pytest

from ev_charging_dashboard.analytics import aggregate_by_country, impact_index, opportunity_index
from ev_charging_dashboard.data import REQUIRED_COLS, load_main


def _make_df(**overrides):
    row = {
        "id": 1,
        "name": "Station A",
        "city": "cairo",
        "country_code": "eg",
        "latitude": 30.0444,
        "longitude": 31.2357,
        "ports": 2,
        "power_kw": 50.0,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_missing_columns_raises(tmp_path) -> None:
    df = _make_df().drop(columns=["power_kw"])
    p = tmp_path / "bad.csv"
    df.to_csv(p, index=False)

    with pytest.raises(ValueError) as e:
        load_main(str(p))

    assert "missing required columns" in str(e.value).lower()


def test_cleaning_and_types(tmp_path) -> None:
    df = _make_df(ports="-3", power_kw="120", country_code="us", city=None)
    p = tmp_path / "ok.csv"
    df.to_csv(p, index=False)

    out = load_main(str(p))

    assert set(REQUIRED_COLS).issubset(out.columns)
    assert out.loc[0, "ports"] == 1
    assert out.loc[0, "power_kw"] == 120.0
    assert out.loc[0, "country_code"] == "US"
    assert out.loc[0, "city"] == "Unknown"
    assert bool(out.loc[0, "is_fast_dc"]) in {True, False}
    assert "kw_per_port" in out.columns
    assert np.isfinite(out.loc[0, "kw_per_port"]) or np.isnan(out.loc[0, "kw_per_port"])


def test_drops_missing_lat_lon(tmp_path) -> None:
    df = pd.concat([_make_df(latitude=np.nan), _make_df(id=2)], ignore_index=True)
    p = tmp_path / "mix.csv"
    df.to_csv(p, index=False)

    out = load_main(str(p))

    assert len(out) == 1
    assert int(out.iloc[0]["id"]) == 2


def test_is_fast_dc_string_values_are_parsed_explicitly(tmp_path) -> None:
    df = pd.concat(
        [
            _make_df(id=1, is_fast_dc="False", power_kw=350.0),
            _make_df(id=2, is_fast_dc="0", power_kw=350.0),
            _make_df(id=3, is_fast_dc="true", power_kw=20.0),
            _make_df(id=4, is_fast_dc="yes", power_kw=20.0),
        ],
        ignore_index=True,
    )
    p = tmp_path / "bools.csv"
    df.to_csv(p, index=False)

    out = load_main(str(p))

    assert out["is_fast_dc"].tolist() == [False, False, True, True]


def test_missing_and_invalid_power_do_not_change_averages(tmp_path) -> None:
    df = pd.concat(
        [
            _make_df(id=1, power_kw=20.0),
            _make_df(id=2, power_kw=40.0),
            _make_df(id=3, power_kw=np.nan),
            _make_df(id=4, power_kw=0.0),
            _make_df(id=5, power_kw=-7.0),
            _make_df(id=6, power_kw=1_000_000.0),
        ],
        ignore_index=True,
    )
    p = tmp_path / "power.csv"
    df.to_csv(p, index=False)

    out = load_main(str(p))
    country = aggregate_by_country(out).iloc[0]

    assert len(out) == 6
    assert out["power_kw"].mean() == pytest.approx(30.0)
    assert country["stations"] == 6
    assert country["avg_power_kw"] == pytest.approx(30.0)
    assert country["avg_kw_per_port"] == pytest.approx(15.0)


def test_scores_stay_finite_when_a_country_has_no_power_data(tmp_path) -> None:
    df = pd.concat(
        [_make_df(id=1, country_code="eg"), _make_df(id=2, country_code="uz", power_kw=np.nan)],
        ignore_index=True,
    )
    p = tmp_path / "countries.csv"
    df.to_csv(p, index=False)

    countries = aggregate_by_country(load_main(str(p)))

    assert np.isfinite(impact_index(countries)["impact_score"]).all()
    assert np.isfinite(opportunity_index(countries)["opportunity_score"]).all()
