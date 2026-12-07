"""Compute and validate exact pure-truck TSP baselines for all 100 instances."""

from __future__ import annotations

import contextlib
import io
import json
import time

import pandas as pd

from io_utils import (
    REPO_ROOT,
    ensure_repo_cwd,
    load_archive_summary,
    load_instance,
    load_problems_info,
)

import solve_tsp_callback


def main() -> None:
    ensure_repo_cwd()
    problems_df = load_problems_info()
    out_dir = REPO_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "tsp_baseline_100.csv"

    existing_rows = {}
    if out_csv.is_file():
        prev_df = pd.read_csv(out_csv)
        for _, row in prev_df.iterrows():
            existing_rows[str(row["ProblemName"]).strip()] = row.to_dict()

    records = []
    solved_now = 0
    total_count = len(problems_df)

    for idx, row in problems_df.iterrows():
        prob_name = str(row["ProblemName"]).strip()
        num_cust = int(row["numCust"])
        city = str(row["city"]).strip()

        if prob_name in existing_rows:
            rec = existing_rows[prob_name]
            records.append(rec)
            continue

        node, vehicle, travel = load_instance(
            prob_name, vehicle_file_id=101, num_uavs=1, include_uav_travel=False
        )
        buf = io.StringIO()
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(buf):
            obj_val, _assignments, _packages, tour = solve_tsp_callback.solve_tsp_callback(
                node, vehicle, travel
            )
        elapsed = time.perf_counter() - t0

        tour_len = len(tour)
        if obj_val <= 0 or tour_len != num_cust + 2:
            raise AssertionError(
                f"Invalid TSP result for {prob_name}: ofv={obj_val}, tour_len={tour_len}, expected={num_cust + 2}"
            )

        rec = {
            "ProblemName": prob_name,
            "numCust": num_cust,
            "city": city,
            "tsp_ofv": float(obj_val),
            "solve_time_sec": round(elapsed, 4),
            "tour_len": tour_len,
            "tour": "-".join(str(x) for x in tour),
        }
        records.append(rec)
        solved_now += 1

        # Save incremental progress safely
        pd.DataFrame(records).to_csv(out_csv, index=False)

    tsp_df = pd.DataFrame(records)
    tsp_df.to_csv(out_csv, index=False)
    print(f"TSP baseline ready: {len(tsp_df)}/{total_count} instances (newly solved: {solved_now})")
    print(f"Saved CSV: {out_csv}\n")

    print("=== Pure-Truck TSP Summary by (city, numCust) ===")
    grouped = (
        tsp_df.groupby(["city", "numCust"], as_index=False)
        .agg(
            count=("ProblemName", "count"),
            mean_tsp_ofv=("tsp_ofv", "mean"),
            total_time_sec=("solve_time_sec", "sum"),
            max_time_sec=("solve_time_sec", "max"),
        )
        .sort_values(["city", "numCust"])
    )
    print(grouped.to_string(index=False))

    # Cross-check against performance_summary_archive.csv
    archive_df = load_archive_summary()
    merged = archive_df.merge(
        tsp_df[["ProblemName", "city", "tsp_ofv"]],
        left_on="problemName",
        right_on="ProblemName",
        how="left",
    )
    if merged["tsp_ofv"].isna().any():
        missing = merged[merged["tsp_ofv"].isna()]["problemName"].unique().tolist()
        raise AssertionError(f"Archive instances missing from TSP baseline: {missing}")

    merged["savings_pct"] = (merged["tsp_ofv"] - merged["ofv"]) / merged["tsp_ofv"] * 100.0

    ip_opt = merged[
        (merged["problemType"] == 1)
        & (merged["isOptimal"] == True)  # noqa: E712
        & (merged["requireTruckAtDepot"] == True)  # noqa: E712
        & (merged["requireDriver"] == True)  # noqa: E712
        & (merged["Etype"] == 1)
    ]
    heur_all = merged[(merged["problemType"] == 2) & (merged["Etype"] == 1)]

    print(f"\n=== Cross-check vs Archive ({len(merged)} rows) ===")
    print(
        f"  8-cust Optimal IP rows: {len(ip_opt)}/320 | "
        f"Mean savings vs TSP: {ip_opt['savings_pct'].mean():.2f}% | "
        f"Min savings: {ip_opt['savings_pct'].min():.2f}%"
    )
    ip_by_city_uav = (
        ip_opt.groupby(["city", "numUAVs"], as_index=False)
        .agg(
            opt_count=("ofv", "count"),
            mean_ofv=("ofv", "mean"),
            mean_tsp=("tsp_ofv", "mean"),
            mean_savings_pct=("savings_pct", "mean"),
        )
        .sort_values(["city", "numUAVs"])
    )
    print("\n--- 8-cust Optimal IP Savings vs TSP by (city, numUAVs) ---")
    print(ip_by_city_uav.to_string(index=False))

    heur_by_n_uav = (
        heur_all.groupby(["numCustomers", "numUAVs"], as_index=False)
        .agg(
            count=("ofv", "count"),
            mean_savings_pct=("savings_pct", "mean"),
            mean_time_sec=("totalTime", "mean"),
        )
        .sort_values(["numCustomers", "numUAVs"])
    )
    print("\n--- Archive Heuristic (8-100 cust) Savings vs TSP ---")
    print(heur_by_n_uav.to_string(index=False))

    check_summary = {
        "total_tsp_instances": int(len(tsp_df)),
        "total_tsp_solve_time_sec": round(float(tsp_df["solve_time_sec"].sum()), 4),
        "max_tsp_solve_time_sec": round(float(tsp_df["solve_time_sec"].max()), 4),
        "archive_rows_checked": int(len(merged)),
        "ip_8cust_optimal_count": int(len(ip_opt)),
        "ip_8cust_mean_savings_pct": round(float(ip_opt["savings_pct"].mean()), 4),
        "ip_8cust_min_savings_pct": round(float(ip_opt["savings_pct"].min()), 4),
    }
    check_path = out_dir / "tsp_archive_check.json"
    check_path.write_text(json.dumps(check_summary, indent=2), encoding="utf-8")
    print(f"\nSaved archive check summary to: {check_path}")


if __name__ == "__main__":
    main()
