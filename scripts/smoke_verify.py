"""End-to-end smoke verification for c:\\code\\mfstsp-01 solvers and CLI."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import time
from pathlib import Path

from io_utils import (
    REPO_ROOT,
    count_package_types,
    ensure_repo_cwd,
    load_archive_summary,
    load_instance,
)

import solve_mfstsp_IP
import solve_mfstsp_heuristic


def lookup_archive_row(
    archive_df,
    problem_name: str,
    vehicle_file_id: int,
    problem_type: int,
    num_uavs: int,
):
    """Find matching baseline row in performance_summary_archive.csv."""
    mask = (
        (archive_df["problemName"] == problem_name)
        & (archive_df["vehicleFileID"] == vehicle_file_id)
        & (archive_df["problemType"] == problem_type)
        & (archive_df["numUAVs"] == num_uavs)
        & (archive_df["requireTruckAtDepot"] == True)  # noqa: E712
        & (archive_df["requireDriver"] == True)  # noqa: E712
        & (archive_df["Etype"] == 1)
    )
    matches = archive_df[mask]
    if len(matches) != 1:
        raise ValueError(
            f"Expected 1 archive row for {(problem_name, vehicle_file_id, problem_type, num_uavs)}, found {len(matches)}"
        )
    return matches.iloc[0]


def run_ip_checks(archive_df) -> list[dict]:
    """Run exact MILP smoke checks against archive."""
    ip_cases = [
        ("20170608T121355407419", 101, 1),
        ("20170608T121355407419", 101, 2),
        ("20170608T121355407419", 101, 3),
        ("20170608T121944818056", 101, 1),
    ]
    results = []
    for problem_name, vehicle_id, num_uavs in ip_cases:
        arch = lookup_archive_row(archive_df, problem_name, vehicle_id, 1, num_uavs)
        node, vehicle, travel = load_instance(problem_name, vehicle_id, num_uavs, include_uav_travel=True)

        buf = io.StringIO()
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(buf):
            (
                obj_val,
                _assignments,
                packages,
                is_optimal,
                best_bound,
                waiting_truck,
                waiting_uav,
            ) = solve_mfstsp_IP.solve_mfstsp_IP(
                node, vehicle, travel, cutoffTime=120.0, REQUIRE_TRUCK_AT_DEPOT=True, REQUIRE_DRIVER=True, Etype=1
            )
        elapsed = time.perf_counter() - t0
        num_uav_cust, num_truck_cust = count_package_types(node, packages)

        arch_ofv = float(arch["ofv"])
        arch_time = float(arch["totalTime"])
        diff = float(obj_val) - arch_ofv

        passed = bool(is_optimal) and abs(diff) < 1e-3
        results.append(
            {
                "problemName": problem_name,
                "vehicleFileID": vehicle_id,
                "numUAVs": num_uavs,
                "ofv": float(obj_val),
                "bestBound": float(best_bound),
                "isOptimal": bool(is_optimal),
                "runtime_sec": round(elapsed, 4),
                "archive_ofv": arch_ofv,
                "archive_runtime_sec": arch_time,
                "speedup": round(arch_time / elapsed, 2) if elapsed > 0 else None,
                "abs_diff": diff,
                "numUAVcust": num_uav_cust,
                "numTruckCust": num_truck_cust,
                "waitingTruck": float(waiting_truck),
                "waitingUAV": float(waiting_uav),
                "passed": passed,
            }
        )
        if not passed:
            raise AssertionError(
                f"IP smoke check failed for {(problem_name, vehicle_id, num_uavs)}: "
                f"ofv={obj_val}, archive={arch_ofv}, isOptimal={is_optimal}"
            )
    return results


def run_heuristic_checks(archive_df) -> list[dict]:
    """Run 3-phase heuristic smoke checks against archive."""
    heur_cases = [
        ("20170608T121355407419", 101, 2),
        ("20170608T121944818056", 101, 2),
        ("20170608T121632668184", 101, 3),
    ]
    results = []
    for problem_name, vehicle_id, num_uavs in heur_cases:
        arch = lookup_archive_row(archive_df, problem_name, vehicle_id, 2, num_uavs)
        node, vehicle, travel = load_instance(problem_name, vehicle_id, num_uavs, include_uav_travel=True)

        buf = io.StringIO()
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(buf):
            (
                obj_val,
                _assignments,
                packages,
                waiting_truck,
                waiting_uav,
            ) = solve_mfstsp_heuristic.solve_mfstsp_heuristic(
                node,
                vehicle,
                travel,
                cutoffTime=5.0,
                problemName=problem_name,
                problemType=2,
                REQUIRE_TRUCK_AT_DEPOT=True,
                REQUIRE_DRIVER=True,
                Etype=1,
                ITER=1,
            )
        elapsed = time.perf_counter() - t0
        num_uav_cust, num_truck_cust = count_package_types(node, packages)

        arch_ofv = float(arch["ofv"])
        arch_time = float(arch["totalTime"])
        diff = float(obj_val) - arch_ofv
        rel_diff_pct = (diff / arch_ofv) * 100.0 if arch_ofv > 0 else 0.0

        passed = float(obj_val) > 0 and abs(rel_diff_pct) <= 5.0
        results.append(
            {
                "problemName": problem_name,
                "vehicleFileID": vehicle_id,
                "numUAVs": num_uavs,
                "ofv": float(obj_val),
                "runtime_sec": round(elapsed, 4),
                "archive_ofv": arch_ofv,
                "archive_runtime_sec": arch_time,
                "diff": diff,
                "rel_diff_pct": round(rel_diff_pct, 4),
                "numUAVcust": num_uav_cust,
                "archive_numUAVcust": int(arch["numUAVcust"]),
                "numTruckCust": num_truck_cust,
                "archive_numTruckCust": int(arch["numTruckCust"]),
                "waitingTruck": float(waiting_truck),
                "waitingUAV": float(waiting_uav),
                "passed": passed,
            }
        )
        if not passed:
            raise AssertionError(
                f"Heuristic smoke check failed for {(problem_name, vehicle_id, num_uavs)}: "
                f"ofv={obj_val}, archive={arch_ofv}, rel_diff_pct={rel_diff_pct:.2f}%"
            )
    return results


def run_cli_check() -> dict:
    """Verify main.py CLI end-to-end and restore modified CSV files afterwards."""
    perf_file = REPO_ROOT / "performance_summary.csv"
    sol_file = REPO_ROOT / "Problems" / "20170608T121355407419" / "tbl_solutions_101_2_Heuristic.csv"

    perf_existed = perf_file.exists()
    perf_backup = perf_file.read_bytes() if perf_existed else None
    perf_lines_before = len(perf_backup.decode("utf-8", errors="replace").splitlines()) if perf_backup else 0

    sol_existed = sol_file.exists()
    sol_backup = sol_file.read_bytes() if sol_existed else None

    cmd = [
        sys.executable,
        "main.py",
        "20170608T121355407419",
        "101",
        "5",
        "2",
        "2",
        "-1",
        "1",
        "1",
        "1",
        "1",
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"main.py exited with {proc.returncode}.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        if "Objective Function Value:" not in proc.stdout:
            raise AssertionError("Expected 'Objective Function Value:' in main.py stdout")

        perf_lines_after = len(perf_file.read_text(encoding="utf-8", errors="replace").splitlines())
        row_appended = perf_lines_after == perf_lines_before + 1
        if not row_appended:
            raise AssertionError(
                f"Expected 1 row appended to performance_summary.csv ({perf_lines_before} -> {perf_lines_after})"
            )

        obj_line = [ln for ln in proc.stdout.splitlines() if "Objective Function Value:" in ln][-1]
        cli_ofv = float(obj_line.split(":", 1)[1].strip())
        return {
            "command": " ".join(cmd[1:]),
            "returncode": proc.returncode,
            "ofv": cli_ofv,
            "runtime_sec": round(elapsed, 4),
            "row_appended": row_appended,
            "sol_file_created_or_updated": sol_file.exists(),
            "passed": True,
        }
    finally:
        if perf_existed and perf_backup is not None:
            perf_file.write_bytes(perf_backup)
        elif not perf_existed and perf_file.exists():
            perf_file.unlink()

        if sol_existed and sol_backup is not None:
            sol_file.write_bytes(sol_backup)
        elif not sol_existed and sol_file.exists():
            sol_file.unlink()


def main() -> None:
    ensure_repo_cwd()
    archive_df = load_archive_summary()

    ip_results = run_ip_checks(archive_df)
    heur_results = run_heuristic_checks(archive_df)
    cli_result = run_cli_check()

    report = {
        "ip_checks": ip_results,
        "heuristic_checks": heur_results,
        "cli_check": cli_result,
    }
    out_dir = REPO_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "smoke_verify.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== Exact IP Smoke Checks ===")
    for r in ip_results:
        print(
            f"  {r['problemName']} | v={r['vehicleFileID']} | uavs={r['numUAVs']} | "
            f"ofv={r['ofv']:.6f} (arch={r['archive_ofv']:.6f}, diff={r['abs_diff']:.2e}) | "
            f"opt={r['isOptimal']} | time={r['runtime_sec']:.3f}s vs {r['archive_runtime_sec']:.3f}s "
            f"({r['speedup']}x)"
        )

    print("\n=== 3-Phase Heuristic Smoke Checks ===")
    for r in heur_results:
        print(
            f"  {r['problemName']} | v={r['vehicleFileID']} | uavs={r['numUAVs']} | "
            f"ofv={r['ofv']:.6f} (arch={r['archive_ofv']:.6f}, rel={r['rel_diff_pct']:+.4f}%) | "
            f"uavCust={r['numUAVcust']}/{r['archive_numUAVcust']} | "
            f"time={r['runtime_sec']:.3f}s vs {r['archive_runtime_sec']:.3f}s"
        )

    print("\n=== main.py CLI End-to-End Check ===")
    print(
        f"  rc={cli_result['returncode']} | ofv={cli_result['ofv']:.6f} | "
        f"row_appended={cli_result['row_appended']} | time={cli_result['runtime_sec']:.3f}s | "
        f"repo_restored=True"
    )
    print(f"\nSaved smoke report to: {out_path}")


if __name__ == "__main__":
    main()
