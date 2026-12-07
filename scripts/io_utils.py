"""Shared I/O and instance-loading utilities for c:\\code\\mfstsp-01 experiments."""

from __future__ import annotations

import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import distance_functions  # noqa: E402
from parseCSV import parseCSV  # noqa: E402
from parseCSVstring import parseCSVstring  # noqa: E402

NODE_TYPE_DEPOT = 0
NODE_TYPE_CUST = 1

TYPE_TRUCK = 1
TYPE_UAV = 2


def make_dict():
    """Return a nested defaultdict matching main.py's structure."""
    return defaultdict(make_dict)


class NodeData:
    """Node attributes matching main.make_node."""

    def __init__(
        self,
        nodeType: int,
        latDeg: float,
        lonDeg: float,
        altMeters: float,
        parcelWtLbs: float,
        serviceTimeTruck: float,
        serviceTimeUAV: float,
        address: str,
    ) -> None:
        self.nodeType = nodeType
        self.latDeg = latDeg
        self.lonDeg = lonDeg
        self.altMeters = altMeters
        self.parcelWtLbs = parcelWtLbs
        self.serviceTimeTruck = serviceTimeTruck
        self.serviceTimeUAV = serviceTimeUAV
        self.address = address


class VehicleData:
    """Vehicle attributes matching main.make_vehicle."""

    def __init__(
        self,
        vehicleType: int,
        takeoffSpeed: float,
        cruiseSpeed: float,
        landingSpeed: float,
        yawRateDeg: float,
        cruiseAlt: float,
        capacityLbs: float,
        launchTime: float,
        recoveryTime: float,
        serviceTime: float,
        batteryPower: float,
        flightRange: str,
    ) -> None:
        self.vehicleType = vehicleType
        self.takeoffSpeed = takeoffSpeed
        self.cruiseSpeed = cruiseSpeed
        self.landingSpeed = landingSpeed
        self.yawRateDeg = yawRateDeg
        self.cruiseAlt = cruiseAlt
        self.capacityLbs = capacityLbs
        self.launchTime = launchTime
        self.recoveryTime = recoveryTime
        self.serviceTime = serviceTime
        self.batteryPower = batteryPower
        self.flightRange = flightRange


class TravelData:
    """Arc travel attributes matching main.make_travel."""

    def __init__(
        self,
        takeoffTime: float,
        flyTime: float,
        landTime: float,
        totalTime: float,
        takeoffDistance: float,
        flyDistance: float,
        landDistance: float,
        totalDistance: float,
    ) -> None:
        self.takeoffTime = takeoffTime
        self.flyTime = flyTime
        self.landTime = landTime
        self.totalTime = totalTime
        self.takeoffDistance = takeoffDistance
        self.flyDistance = flyDistance
        self.landDistance = landDistance
        self.totalDistance = totalDistance


def load_instance(
    problem_name: str,
    vehicle_file_id: int,
    num_uavs: int,
    include_uav_travel: bool = True,
) -> Tuple[Dict[int, NodeData], Dict[int, VehicleData], defaultdict]:
    """Load fresh (node, vehicle, travel) dictionaries for an mFSTSP instance.

    Note: solvers mutate `node` in-place by adding `node[c+1]`, so callers
    should load a fresh instance before each solver invocation.
    """
    problems_dir = REPO_ROOT / "Problems"
    locations_file = problems_dir / problem_name / "tbl_locations.csv"
    vehicles_file = problems_dir / f"tbl_vehicles_{int(vehicle_file_id)}.csv"
    distmatrix_file = problems_dir / problem_name / "tbl_truck_travel_data_PG.csv"

    if not locations_file.is_file():
        raise FileNotFoundError(f"Missing locations file: {locations_file}")
    if not vehicles_file.is_file():
        raise FileNotFoundError(f"Missing vehicles file: {vehicles_file}")
    if not distmatrix_file.is_file():
        raise FileNotFoundError(f"Missing truck travel matrix: {distmatrix_file}")

    node: Dict[int, NodeData] = {}
    vehicle: Dict[int, VehicleData] = {}
    travel = defaultdict(make_dict)

    tmp_uavs = 0
    raw_vehicles = parseCSVstring(
        str(vehicles_file),
        returnJagged=False,
        fillerValue=-1,
        delimiter=",",
        commentChar="%",
    )
    for row in raw_vehicles:
        vehicle_id = int(row[0])
        vehicle_type = int(row[1])
        v_obj = VehicleData(
            vehicleType=vehicle_type,
            takeoffSpeed=float(row[2]),
            cruiseSpeed=float(row[3]),
            landingSpeed=float(row[4]),
            yawRateDeg=float(row[5]),
            cruiseAlt=float(row[6]),
            capacityLbs=float(row[7]),
            launchTime=float(row[8]),
            recoveryTime=float(row[9]),
            serviceTime=float(row[10]),
            batteryPower=float(row[11]),
            flightRange=str(row[12]).strip(),
        )
        if vehicle_type == TYPE_UAV:
            tmp_uavs += 1
            if tmp_uavs <= num_uavs:
                vehicle[vehicle_id] = v_obj
        else:
            vehicle[vehicle_id] = v_obj

    raw_locations = parseCSVstring(
        str(locations_file),
        returnJagged=False,
        fillerValue=-1,
        delimiter=",",
        commentChar="%",
    )
    service_time_truck = vehicle[1].serviceTime
    service_time_uav = vehicle[2].serviceTime if (num_uavs > 0 and 2 in vehicle) else 0.0

    for row in raw_locations:
        node_id = int(row[0])
        node_type = int(row[1])
        lat_deg = float(row[2])
        lon_deg = float(row[3])
        alt_meters = float(row[4])
        parcel_wt_lbs = float(row[5])
        if len(row) == 10:
            address = f"{row[6]}, {row[7]}, {row[8]}, {row[9]}"
        else:
            address = ""

        node[node_id] = NodeData(
            nodeType=node_type,
            latDeg=lat_deg,
            lonDeg=lon_deg,
            altMeters=alt_meters,
            parcelWtLbs=parcel_wt_lbs,
            serviceTimeTruck=service_time_truck,
            serviceTimeUAV=service_time_uav,
            address=address,
        )

    raw_truck = parseCSV(
        str(distmatrix_file),
        returnJagged=False,
        fillerValue=-1,
        delimiter=",",
    )
    for row in raw_truck:
        from_id = int(row[0])
        to_id = int(row[1])
        tmp_time = float(row[2])
        tmp_dist = float(row[3])
        for vehicle_id, v_obj in vehicle.items():
            if v_obj.vehicleType == TYPE_TRUCK:
                travel[vehicle_id][from_id][to_id] = TravelData(
                    0.0, tmp_time, 0.0, tmp_time, 0.0, tmp_dist, 0.0, tmp_dist
                )

    if include_uav_travel:
        for vehicle_id, v_obj in vehicle.items():
            if v_obj.vehicleType == TYPE_UAV:
                for i in node:
                    for j in node:
                        if j == i:
                            travel[vehicle_id][i][j] = TravelData(
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                            )
                        else:
                            (
                                takeoff_time,
                                fly_time,
                                land_time,
                                total_time,
                                takeoff_dist,
                                fly_dist,
                                land_dist,
                                total_dist,
                            ) = distance_functions.calcMultirotorTravelTime(
                                v_obj.takeoffSpeed,
                                v_obj.cruiseSpeed,
                                v_obj.landingSpeed,
                                v_obj.yawRateDeg,
                                node[i].altMeters,
                                v_obj.cruiseAlt,
                                node[j].altMeters,
                                node[i].latDeg,
                                node[i].lonDeg,
                                node[j].latDeg,
                                node[j].lonDeg,
                                -361,
                                -361,
                            )
                            travel[vehicle_id][i][j] = TravelData(
                                takeoff_time,
                                fly_time,
                                land_time,
                                total_time,
                                takeoff_dist,
                                fly_dist,
                                land_dist,
                                total_dist,
                            )

    return node, vehicle, travel


def load_problems_info() -> pd.DataFrame:
    """Load problems_info.csv, handling the leading '%' header prefix."""
    path = REPO_ROOT / "problems_info.csv"
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()

    if not lines:
        raise ValueError(f"Empty file: {path}")

    header_line = lines[0].lstrip("%").strip()
    columns = [col.strip() for col in header_line.split(",")]
    df = pd.read_csv(path, skiprows=1, names=columns)
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip()
    df["numCust"] = df["numCust"].astype(int)
    return df


def _to_bool(series: pd.Series) -> pd.Series:
    """Normalize boolean or string 'True'/'False' column values to bool."""
    if pd.api.types.is_bool_dtype(series):
        return series
    return series.astype(str).str.strip().str.lower().map({"true": True, "false": False})


def load_archive_summary() -> pd.DataFrame:
    """Load performance_summary_archive.csv with trimmed column/string values."""
    path = REPO_ROOT / "performance_summary_archive.csv"
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = [col.strip() for col in df.columns]
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip()
    for bool_col in ("isOptimal", "requireTruckAtDepot", "requireDriver"):
        if bool_col in df.columns:
            df[bool_col] = _to_bool(df[bool_col])
    return df


def count_package_types(node: Dict[int, NodeData], packages: dict) -> Tuple[int, int]:
    """Return (numUAVcust, numTruckCust) matching main.py logic."""
    num_uav_cust = 0
    num_truck_cust = 0
    for node_id, pkg in packages.items():
        if node[node_id].nodeType == NODE_TYPE_CUST:
            if pkg.packageType == TYPE_UAV:
                num_uav_cust += 1
            else:
                num_truck_cust += 1
    return num_uav_cust, num_truck_cust


def ensure_repo_cwd() -> None:
    """Set working directory to REPO_ROOT for solver routines expecting relative paths."""
    os.chdir(REPO_ROOT)
