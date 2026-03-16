# -*- coding: utf-8 -*-
"""
Created on Mon Mar  9 13:17:31 2026

@author: kovtuno
"""

import os
import numpy as np
import pandas as pd


def percent_zeros(values):
    values = np.asarray(values)
    return (np.sum(values == 0) / len(values)) * 100


def load_power_insolation(power_csv):
    """
    Load NASA POWER daily insolation file.
    Expected columns after header:
        YEAR, MO, DY, ALLSKY_SFC_SW_DWN
    """
    df = pd.read_csv(power_csv, skiprows=9)

    df["date"] = pd.to_datetime(
        dict(year=df["YEAR"], month=df["MO"], day=df["DY"]),
        errors="coerce"
    )

    df = df.rename(columns={"ALLSKY_SFC_SW_DWN": "insolation"})
    df = df[["date", "insolation"]].copy()

    df["insolation"] = df["insolation"].replace(-999, np.nan)

    return df


def extract_features(root_path, dest_path, insolation_df=None, group_name="control"):
    """
    Extract daily features for one diagnostic group.

    Expected structure:
        root_path/
            control-info.csv
            depression-info.csv
            schizophrenia-info.csv
            control/<user>.csv
            depression/<user>.csv
            schizophrenia/<user>.csv
    """

    info_path = os.path.join(root_path, f"{group_name}-info.csv")
    info = pd.read_csv(info_path)

    all_rows = []

    for _, row in info.iterrows():
        user = row["number"]
        days = int(row["days"])

        user_file = os.path.join(root_path, group_name, f"{user}.csv")
        data = pd.read_csv(user_file)

        data["date"] = pd.to_datetime(data["date"], errors="coerce")

        dates = pd.Series(data["date"]).drop_duplicates().iloc[:days]

        for d in dates:
            tmp = data.loc[data["date"] == d].copy()

            if len(tmp) < 1440:
                continue

            values = tmp["activity"].to_numpy()

            instance = {
                "user": user,
                "date": d,
                "mean": np.mean(values),
                "sd": np.std(values, ddof=1),
                "pctZeros": percent_zeros(values),
                "median": np.median(values),
                "q25": np.quantile(values, 0.25),
                "q75": np.quantile(values, 0.75),
                "total_activity": np.sum(values),
                "class": group_name
            }

            all_rows.append(instance)

    all_df = pd.DataFrame(all_rows)

    if insolation_df is not None and not all_df.empty:
        all_df["date"] = pd.to_datetime(all_df["date"])
        all_df = all_df.merge(insolation_df, on="date", how="left")

    os.makedirs(dest_path, exist_ok=True)
    out_file = os.path.join(dest_path, f"{group_name}-features.csv")
    all_df.to_csv(out_file, index=False)
    print(f"Saved: {out_file}")

    return all_df


def merge_features(path):
    files = [
        os.path.join(path, "control-features.csv"),
        os.path.join(path, "depression-features.csv"),
        os.path.join(path, "schizophrenia-features.csv")
    ]

    dfs = [pd.read_csv(f) for f in files]
    result = pd.concat(dfs, ignore_index=True)

    out_file = os.path.join(path, "features.csv")
    result.to_csv(out_file, index=False)
    print(f"Saved: {out_file}")

    return result


def compute_coupling_index(df, activity_col="mean", insolation_col="insolation", min_days=3):
    """
    Subject-level coupling index:
    Pearson correlation across days between daily activity and daily insolation.

    Returns one row per subject.
    """
    results = []

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    for user, sub in df.groupby("user"):
        sub = sub.dropna(subset=[activity_col, insolation_col]).copy()
        n_days = len(sub)

        if n_days < min_days:
            coupling = np.nan
        elif sub[activity_col].nunique() < 2 or sub[insolation_col].nunique() < 2:
            coupling = np.nan
        else:
            coupling = sub[activity_col].corr(sub[insolation_col])

        results.append({
            "user": user,
            "class": sub["class"].iloc[0] if n_days > 0 else np.nan,
            "n_days": n_days,
            "coupling_index": coupling,
            "activity_mean_across_days": sub[activity_col].mean() if n_days > 0 else np.nan,
            "insolation_mean_across_days": sub[insolation_col].mean() if n_days > 0 else np.nan
        })

    return pd.DataFrame(results)


def compute_lagged_coupling_index(df, activity_col="mean", insolation_col="insolation", min_days=4):
    """
    Optional version using previous-day insolation.
    Useful if behavior responds with a lag.
    """
    results = []

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    for user, sub in df.groupby("user"):
        sub = sub.sort_values("date").copy()
        sub["insolation_prev_day"] = sub[insolation_col].shift(1)
        sub = sub.dropna(subset=[activity_col, "insolation_prev_day"])

        n_days = len(sub)

        if n_days < min_days:
            coupling = np.nan
        elif sub[activity_col].nunique() < 2 or sub["insolation_prev_day"].nunique() < 2:
            coupling = np.nan
        else:
            coupling = sub[activity_col].corr(sub["insolation_prev_day"])

        results.append({
            "user": user,
            "class": sub["class"].iloc[0] if n_days > 0 else np.nan,
            "n_days_lagged": n_days,
            "lagged_coupling_index": coupling
        })

    return pd.DataFrame(results)