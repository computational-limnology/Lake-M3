"""Tests for the high-frequency / profile observation subsets
(data_tools.py flag-hf-wq, load_water_quality_dataframe(o2_obs=...),
temp_obs="hf", calibrate_M3_jax.py --o2-obs). Run: python tests/test_obs_subsets.py"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import data_tools as DT  # noqa: E402


def _synthetic_wq():
    rows = []
    day = pd.Timestamp("2020-07-01")
    # buoy: 0.5 m every 10 min plus a synthetic 0 m copy (fix-surface), incl. 07:00
    for k in range(144):
        t = day + pd.Timedelta(minutes=10 * k)
        v = f"{8 + 0.01 * k:.2f}"
        rows += [(t, 0.0, "do", v), (t, 0.5, "do", v)]
    # manual profile at 07:00 on the same day: 0..10 m (0.5 m coincides with a buoy depth)
    t7 = day + pd.Timedelta(hours=7)
    for z in np.arange(0, 10.5, 1.0).tolist() + [0.5]:
        rows.append((t7 + pd.Timedelta(seconds=30), z, "do", "7.1"))
    # profile on a day without buoy
    for z in (0.0, 2.0, 4.0, 6.0):
        rows.append((pd.Timestamp("2020-02-10 07:00"), z, "do", "12.5"))
    # sparse POC sample (one depth + synthetic surface) and DOC
    rows += [(pd.Timestamp("2020-07-03 07:00"), 0.0, "poc", "0.4"), (pd.Timestamp("2020-07-03 07:00"), 1.0, "poc", "0.4"),
             (pd.Timestamp("2020-07-03 07:00"), 1.0, "doc", "5.0")]
    df = pd.DataFrame(rows, columns=["datetime", "depth", "variable", "observation"])
    df["datetime"] = df["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df["unit"] = "mgL"
    return df


def test_flag_rule():
    df = _synthetic_wq()
    f = DT.flag_high_frequency_wq(df)
    do = df["variable"] == "do"
    is_buoy = do & (df["datetime"].str.startswith("2020-07-01")) & ~df["observation"].eq("7.1")
    assert np.array_equal(f[is_buoy.to_numpy()], np.ones(is_buoy.sum()))      # all buoy rows, incl. 07:00 and 0 m copies
    assert f[~is_buoy.to_numpy()].sum() == 0                                  # profiles (also at 0.5 m on a buoy day), POC, DOC
    print(f"OK  flag rule: {int(f.sum())} buoy rows flagged, {int((f == 0).sum())} profile/sparse rows kept as 0")


def test_cli_and_loader():
    with tempfile.TemporaryDirectory() as d:
        _synthetic_wq().to_csv(os.path.join(d, "wq.csv"), index=False)
        pd.DataFrame({"var": ["nx", "wq_ini_file", "u_ini_file"], "Test": ["10", "./wq.csv", "./temp.csv"]}).to_csv(
            os.path.join(d, "run_config.csv"), index=False)
        orig = pd.read_csv(os.path.join(d, "wq.csv"), dtype=str)
        rc = DT.load_run_config(d)
        try:
            DT.load_water_quality_dataframe(d, rc, o2_obs="profiles")
            raise AssertionError("expected an error without the flag column")
        except ValueError as e:
            assert "flag-hf-wq" in str(e)
        DT.main(["flag-hf-wq", d])
        assert os.path.exists(os.path.join(d, "wq.csv.pre_hfflag"))
        new = pd.read_csv(os.path.join(d, "wq.csv"), dtype=str)
        assert new[orig.columns].equals(orig) and "high_frequency" in new      # original text unchanged + flag
        n = {c: DT.load_water_quality_dataframe(d, rc, o2_obs=c) for c in DT.O2_OBS_CHOICES}
        cnt = {c: int((x.variable == "do").sum()) for c, x in n.items()}
        assert cnt["all"] == cnt["hf"] + cnt["profiles"] and cnt["hf"] == 288 and cnt["profiles"] == 16
        for c, x in n.items():                                                # other variables untouched
            assert int((x.variable != "do").sum()) == 3, c
        # temperature "hf" choice
        pd.DataFrame({"datetime": ["2020-01-01 00:00:00"] * 3, "Depth_meter": [0, 1, 2],
                      "Water_Temperature_celsius": [4, 4, 4], "high_frequency": [1, 1, 0]}).to_csv(
            os.path.join(d, "temp.csv"), index=False)
        assert len(DT.load_temperature_dataframe(d, rc, temp_obs="hf")) == 2
        assert len(DT.load_temperature_dataframe(d, rc, temp_obs="profiles")) == 1
    print(f"OK  flag-hf-wq CLI (backup, unchanged text) and loader subsets: O2 all {cnt['all']} = "
          f"hf {cnt['hf']} + profiles {cnt['profiles']}; temp_obs='hf' works")


def test_calibrate_cli():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "src", "calibrate_M3_jax.py"), "--help"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "--o2-obs" in r.stdout
    r = subprocess.run([sys.executable, os.path.join(ROOT, "src", "calibrate_M3_jax.py"), "Ravn", "--o2-obs", "buoy"],
                       capture_output=True, text=True)
    assert r.returncode == 2 and "invalid choice" in r.stderr
    print("OK  calibrate_M3_jax.py --o2-obs listed in --help; invalid choice rejected at parse time")


if __name__ == "__main__":
    test_flag_rule()
    test_cli_and_loader()
    test_calibrate_cli()
    print("OK: observation subsets")
