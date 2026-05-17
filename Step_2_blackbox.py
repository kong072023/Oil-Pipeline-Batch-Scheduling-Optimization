from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any

try:
    import matplotlib.pyplot as plt
    _MATPLOTLIB_IMPORT_ERROR: Optional[Exception] = None
except Exception as exc:
    plt = None
    _MATPLOTLIB_IMPORT_ERROR = exc

DEFAULT_REPORT_PATH = Path(__file__).with_name("BlackBox_Model_Report.txt")
DEFAULT_PLOT_DIR = Path(__file__).with_name("blackbox_outputs")

STATIONS = {
    "IPS": {"alt": 3.0, "qmin": 135.0, "qmax": 300.0, "hmax": 740.0},
    "PS1": {"alt": 21.0, "qmin": None, "qmax": None, "hmax": 1560.0},
    "DS2": {"alt": 21.08, "qmin": 60.0, "qmax": 160.0, "hmax": None},
    "DPS3": {"alt": 72.5, "qmin": 60.0, "qmax": 160.0, "hmax": 1520.0},
    "DS4": {"alt": 52.0, "qmin": 60.0, "qmax": 160.0, "hmax": None},
    "TS": {"alt": 69.0, "qmin": 60.0, "qmax": 160.0, "hmax": None},
}

PIPES = [
    {"name": "IPS-PS1", "start": "IPS", "end": "PS1", "qmin": 135.0, "qmax": 300.0, "L_km": 205.29, "d_mm": 344.4},
    {"name": "PS1-DS2", "start": "PS1", "end": "DS2", "qmin": 135.0, "qmax": 300.0, "L_km": 95.72, "d_mm": 344.4},
    {"name": "DS2-DPS3", "start": "DS2", "end": "DPS3", "qmin": 83.0, "qmax": 300.0, "L_km": 126.19, "d_mm": 261.9},
    {"name": "DPS3-DS4", "start": "DPS3", "end": "DS4", "qmin": 57.0, "qmax": 300.0, "L_km": 73.02, "d_mm": 207.9},
    {"name": "DS4-TS", "start": "DS4", "end": "TS", "qmin": 57.0, "qmax": 160.0, "L_km": 152.64, "d_mm": 207.9},
]

BATCH = {
    1: {"inj": 0.0, "rho": 828.0, "nu": 6.9e-6},
    2: {"inj": 20100.0, "rho": 738.0, "nu": 1.0e-6},
    3: {"inj": 80000.0, "rho": 835.0, "nu": 7.1e-6},
}

DEMANDS = [
    {"station": "DS2", "batch": 1, "Vm": 10500.0, "Tb": 0.0, "Te": 80.0},
    {"station": "DS2", "batch": 2, "Vm": 2400.0, "Tb": 120.0, "Te": 170.0},
    {"station": "DS2", "batch": 3, "Vm": 10800.0, "Tb": 170.0, "Te": 280.0},
    {"station": "DPS3", "batch": 1, "Vm": 7245.0, "Tb": 60.0, "Te": 140.0},
    {"station": "DPS3", "batch": 2, "Vm": 6300.0, "Tb": 140.0, "Te": 240.0},
    {"station": "DPS3", "batch": 3, "Vm": 0.0, "Tb": None, "Te": None},
    {"station": "DS4", "batch": 1, "Vm": 9180.0, "Tb": 0.0, "Te": 200.0},
    {"station": "DS4", "batch": 2, "Vm": 0.0, "Tb": None, "Te": None},
    {"station": "DS4", "batch": 3, "Vm": 0.0, "Tb": None, "Te": None},
]

C1 = 0.8
C2 = 300.0
BETA = 0.0246
M_EXP = 0.25
G = 9.81
PI = math.pi
EPS = 1e-9
M_BIG = 1e7
ETA = {"IPS": 1.0, "PS1": 1.0, "DPS3": 1.0}

NODE_ORDER = ["IPS", "PS1", "DS2", "DPS3", "DS4", "TS"]
DOWNLOAD_ORDER = ["DS2", "DPS3", "DS4"]

def build_volume_coordinates() -> Dict[str, float]:
    x = {"IPS": 0.0}
    cur = 0.0
    for p in PIPES:
        d = p["d_mm"] / 1000.0
        L = p["L_km"] * 1000.0
        cur += PI * d * d / 4.0 * L
        x[p["end"]] = cur
    return x

def segment_batch_fractions(x0: float, x1: float, x2: float, x3: float) -> Dict[int, float]:

    def clip_len(a: float, b: float) -> float:
        return max(0.0, b - a)
    b3 = clip_len(max(x0, 0.0), min(x1, x3))
    b2 = clip_len(max(x0, x3), min(x1, x2))
    b1 = clip_len(max(x0, x2), x1)
    L = max(EPS, x1 - x0)
    return {1: b1 / L, 2: b2 / L, 3: b3 / L}

def mixed_rho_nu(frac: Dict[int, float]) -> Tuple[float, float]:
    rho = sum(frac[i] * BATCH[i]["rho"] for i in [1, 2, 3])
    nu = sum(frac[i] * BATCH[i]["nu"] for i in [1, 2, 3])
    return max(1.0, rho), max(1e-12, nu)

def eq13_da(x_st_i: float, x_j: float) -> float:
    return 0.0 if x_st_i <= x_j else 1.0

def eq14_db(da_i_j: float, da_i1_j: float) -> float:
    return da_i_j - da_i1_j

def eq15_do(da_i_j: float, da_i_jm1: float) -> float:
    return (1.0 - da_i_j) * da_i_jm1

def eq20_x_next(x_st_i: float, q_in_st: float, da_i_j_map: Dict[str, float], q_out_st_map: Dict[str, float], t_st: float) -> float:
    return x_st_i + (q_in_st - sum(da_i_j_map[j] * q_out_st_map[j] for j in DOWNLOAD_ORDER)) * t_st

def eq21_tb(x_j: float, x_st_i: float, da_i_j: float, M: float, q_in_st: float, da_i_j_map: Dict[str, float], q_out_st_map: Dict[str, float]) -> float:
    den = q_in_st - sum(da_i_j_map[j] * q_out_st_map[j] for j in DOWNLOAD_ORDER)
    if den <= EPS:
        return float("inf")
    num = x_j - x_st_i + da_i_j * M
    val = num / den
    return val if val > 0.0 else float("inf")

def eq22_td(m: float, Vm_i_j: float, Vout_st_i_j: float, m2: float, Qout_st_j: float, Db_i_j: float, M: float) -> float:
    return (m + Vm_i_j - Vout_st_i_j) / (m2 + Qout_st_j) + (1.0 - Db_i_j) * M

def eq23_tst(tb_st: float, td_st: float) -> float:
    return min(tb_st, td_st)

def eq24_vout_next(Vout_st_i_j: float, Db_i_j: float, Qout_st_j: float, t_st: float) -> float:
    return Vout_st_i_j + Db_i_j * Qout_st_j * t_st

def eq25_download_start(Tb_i_j: float, T_st: float, Vout_st_i_j: float) -> float:

    return (T_st - Tb_i_j) * Vout_st_i_j

def eq26_download_end(T_st: float, Te_i_j: float, Vm_i_j: float, Vout_st_i_j: float) -> float:

    return (Te_i_j - T_st) * (Vm_i_j - Vout_st_i_j)

def eq27_download_volume(Vm_i_j: float, Vout_st_i_j: float) -> float:
    return Vm_i_j - Vout_st_i_j

def eq28_qd(Qs_st_j: float, Qout_st_j: float) -> float:
    return Qs_st_j - Qout_st_j

def eq29_qs(Qd_st_jm1: float) -> float:
    return Qd_st_jm1

def eq30_qs_bounds(Qs_min_j: Optional[float], Qs_st_j: float, Qs_max_j: Optional[float]) -> bool:
    return (Qs_min_j is None or Qs_st_j >= Qs_min_j - 1e-9) and (Qs_max_j is None or Qs_st_j <= Qs_max_j + 1e-9)

def eq31_qd_bounds(Qd_min_j: Optional[float], Qd_st_j: float, Qd_max_j: Optional[float]) -> bool:
    return (Qd_min_j is None or Qd_st_j >= Qd_min_j - 1e-9) and (Qd_max_j is None or Qd_st_j <= Qd_max_j + 1e-9)

def eq32_hl(Q_m3s: float, nu_m2s: float, d_m: float, L_m: float) -> float:
    if Q_m3s <= 0.0:
        return 0.0
    return BETA * (Q_m3s ** (2.0 - M_EXP)) * (nu_m2s ** M_EXP) * L_m / (d_m ** (5.0 - M_EXP))

def eq35_pLs(pLfs: float, pLhs: float) -> float:
    return pLfs + pLhs

def eq36_pLd(pLfd: float, pLhd: float) -> float:
    return pLfd + pLhd

def eq41_pressure_start_ok(sum_pLs_to_j: float, sum_pPmax_to_j: float) -> bool:
    return sum_pLs_to_j <= sum_pPmax_to_j + 1e-6

def eq42_pressure_end_ok(sum_pLd_to_j: float, sum_pPmax_to_j: float) -> bool:
    return sum_pLd_to_j <= sum_pPmax_to_j + 1e-6

def eq4_nu_mix(nu_i: float, nu_i_minus_1: float) -> float:
    a = math.log10(max(1e-12, math.log10(nu_i * 1e6 + 0.89)))
    b = math.log10(max(1e-12, math.log10(nu_i_minus_1 * 1e6 + 0.89)))
    y = 0.5 * (a + b)
    return max(1e-12, (10.0 ** (10.0 ** y) - 0.89) / 1e6)

def eq5_re(m_small: float, do_i_j_map: Dict[str, float], Qs_st_j_map_m3s: Dict[str, float], d_j_map_m: Dict[str, float], nu_m_i: float) -> float:
    val = m_small
    for pname, do_ij in do_i_j_map.items():
        d = d_j_map_m[pname]
        Q = Qs_st_j_map_m3s[pname]
        val += do_ij * (4.0 * Q) / (PI * d * max(1e-12, nu_m_i))
    return val

def eq7_d(m_small: float, do_i_j_map: Dict[str, float], d_j_map_m: Dict[str, float]) -> float:
    return m_small + sum(do_i_j_map[pname] * d_j_map_m[pname] for pname in do_i_j_map)

def eq9_Qst(do_i_j_map: Dict[str, float], Qs_st_j_map_m3s: Dict[str, float]) -> float:
    return sum(do_i_j_map[pname] * Qs_st_j_map_m3s[pname] for pname in do_i_j_map)

def eq8_Lst(Qst_i_m3s: float, t_st_h: float, d_st_i_m: float) -> float:
    return (4.0 * Qst_i_m3s / max(EPS, PI * d_st_i_m * d_st_i_m)) * (t_st_h * 3600.0)

def eq11_Cms(Cm_prev_i: float, d_prev_i: float, d_st_i: float) -> float:
    return Cm_prev_i * (d_prev_i / max(EPS, d_st_i)) ** 2

def eq10_Leq(Cms_i: float, d_st_i: float, Re_m_i: float) -> float:
    base = 11.75 * (d_st_i ** 0.5) * (Re_m_i ** (-0.1))
    return (Cms_i / max(EPS, base)) ** 2

def eq6_Cm(da_i_0: float, da_i_J: float, d_st_i: float, Lst_i: float, Leq_i: float, Re_m_i: float, Cm_prev_i: float) -> float:
    term = 11.75 * (d_st_i ** 0.5) * ((Lst_i + Leq_i) ** 0.5) * (Re_m_i ** (-0.1))
    return da_i_0 * (1.0 - da_i_J) * term + da_i_J * Cm_prev_i

def eq2_Pst(pLs_st_j_map: Dict[str, float], pLd_st_j_map: Dict[str, float], Qs_st_j_map_m3s: Dict[str, float], t_st_h: float, eta_map: Dict[str, float]) -> float:
    total_joule = 0.0
    for pname, Q in Qs_st_j_map_m3s.items():
        pump_name = pname.split("-")[0]
        eta = eta_map.get(pump_name, 1.0)
        avg_p = (pLs_st_j_map[pname] + pLd_st_j_map[pname]) / (2.0 * max(EPS, eta))
        total_joule += avg_p * Q * (t_st_h * 3600.0)
    return total_joule / 3.6e6

def eq3_F1(C1_price: float, Pst_list_kwh: List[float]) -> float:
    return C1_price * sum(Pst_list_kwh)

def eq12_F2(C2_i: float, d_J_m: float, Cm_ST_i_map: Dict[int, float]) -> float:
    return sum(C2_i * (PI * d_J_m * d_J_m / 4.0) * Cm_ST_i_map[i] for i in Cm_ST_i_map)

def eq1_Y(F1: float, F2: float) -> float:
    return F1 + F2

@dataclass
class BlackBoxResult:
    Y: float
    F1: float
    F2: float
    penalty: float
    g_max: float
    g_sum: float
    violations: Dict[str, float]
    traj: Optional[Dict[str, Any]] = None

def cumulative_pmax_pressure(node_name: str, rho_ref: float) -> float:
    h = 0.0
    if node_name in ["PS1", "DS2", "DPS3", "DS4", "TS"]:
        h += STATIONS["IPS"]["hmax"] or 0.0
    if node_name in ["DS2", "DPS3", "DS4", "TS"]:
        h += STATIONS["PS1"]["hmax"] or 0.0
    if node_name in ["DS4", "TS"]:
        h += STATIONS["DPS3"]["hmax"] or 0.0
    return rho_ref * G * h

def _add_violation(viol: Dict[str, float], key: str, amount: float) -> None:
    if amount <= 0.0:
        return
    viol[key] = viol.get(key, 0.0) + float(amount)

def _bounds_violation(x: float, lo: Optional[float], hi: Optional[float]) -> float:
    v = 0.0
    if lo is not None and x < lo:
        v += (lo - x)
    if hi is not None and x > hi:
        v += (x - hi)
    return v

def blackbox_evaluate(
    U: List[List[float]],
    t0: float,
    dt_h: float,
    *,
    control_order: Tuple[str, ...] = ("Qin", "Qout_DS2", "Qout_DPS3", "Qout_DS4"),
    penalty_weight: float = 1e6,
    return_traj: bool = False,
) -> BlackBoxResult:

    if dt_h <= 0:
        raise ValueError("dt_h must be positive.")
    if not U:
        raise ValueError("U must be a non-empty list of control rows.")
    n_ctrl = len(control_order)
    for k, row in enumerate(U):
        if len(row) != n_ctrl:
            raise ValueError(f"U[{k}] has length {len(row)} but expected {n_ctrl} controls per row.")

    xcoord = build_volume_coordinates()
    d_map = {p["name"]: p["d_mm"] / 1000.0 for p in PIPES}

    x_if = {1: xcoord["TS"], 2: 0.0, 3: -BATCH[2]["inj"]}
    vout = {(d["station"], d["batch"]): 0.0 for d in DEMANDS}
    cm_prev = {2: 0.0, 3: 0.0}
    d_prev = {2: PIPES[0]["d_mm"] / 1000.0, 3: PIPES[0]["d_mm"] / 1000.0}

    pst_list: List[float] = []
    violations: Dict[str, float] = {}

    traj: Dict[str, Any] = {}
    if return_traj:
        traj = {
            "t": [],
            "x_if": {1: [], 2: [], 3: []},
            "vout": {},
            "flows": [],
            "Y_energy_kwh": [],
            "cm": {2: [], 3: []},
            "g_sum": [],
            "p_required_start": {node: [] for node in NODE_ORDER[1:]},
            "p_required_end": {node: [] for node in NODE_ORDER[1:]},
            "p_available_max": {node: [] for node in NODE_ORDER[1:]},
            "pL_segment_start": {p["name"]: [] for p in PIPES},
            "pL_segment_end": {p["name"]: [] for p in PIPES},
        }
        for d in DEMANDS:
            key = (d["station"], d["batch"])
            traj["vout"][f"{key[0]}_b{key[1]}"] = []

    for k, row in enumerate(U):
        Tst = t0 + k * dt_h

        ctrl = dict(zip(control_order, row))
        qin = float(ctrl.get("Qin", 0.0))
        qout = {
            "DS2": float(ctrl.get("Qout_DS2", 0.0)),
            "DPS3": float(ctrl.get("Qout_DPS3", 0.0)),
            "DS4": float(ctrl.get("Qout_DS4", 0.0)),
        }

        q12 = qin
        q23 = eq28_qd(eq29_qs(q12), qout["DS2"])
        q34 = eq28_qd(eq29_qs(q23), qout["DPS3"])
        q45 = eq28_qd(eq29_qs(q34), qout["DS4"])
        q5 = q45

        q_pipe_h = {"IPS-PS1": q12, "PS1-DS2": q23, "DS2-DPS3": q34, "DPS3-DS4": q45, "DS4-TS": q5}
        q_pipe_s = {kname: max(0.0, v / 3600.0) for kname, v in q_pipe_h.items()}

        da = {i: {} for i in [1, 2, 3]}
        for i in [1, 2, 3]:
            for node in NODE_ORDER[1:]:
                da[i][node] = eq13_da(x_if[i], xcoord[node])

        db = {i: {} for i in [1, 2, 3]}
        for i in [1, 2, 3]:
            for node in DOWNLOAD_ORDER:
                db[i][node] = eq14_db(da[i][node], da[i + 1][node] if (i + 1) in da else 0.0)

        do = {i: {} for i in [1, 2, 3]}
        for i in [1, 2, 3]:
            for p in PIPES:
                da_i_j = da[i][p["end"]]
                if p["start"] == "IPS":
                    da_i_jm1 = 1.0 if x_if[i] > 0.0 else 0.0
                else:
                    da_i_jm1 = da[i][p["start"]]
                do[i][p["name"]] = eq15_do(da_i_j, da_i_jm1)

        x_next = {i: eq20_x_next(x_if[i], qin, da[i], qout, dt_h) for i in [1, 2, 3]}
        for d in DEMANDS:
            key = (d["station"], d["batch"])
            vout[key] = eq24_vout_next(vout[key], db[d["batch"]][d["station"]], qout[d["station"]], dt_h)

        for d in DEMANDS:
            if d["Vm"] <= 0:
                continue
            key = (d["station"], d["batch"])
            if d["Tb"] is not None:
                c25 = eq25_download_start(d["Tb"], Tst, vout[key])
                _add_violation(violations, f"Eq25_start_{d['station']}_b{d['batch']}", max(0.0, -c25))
            if d["Te"] is not None:
                c26 = eq26_download_end(Tst, d["Te"], d["Vm"], vout[key])
                _add_violation(violations, f"Eq26_end_{d['station']}_b{d['batch']}", max(0.0, -c26))
            c27 = eq27_download_volume(d["Vm"], vout[key])
            _add_violation(violations, f"Eq27_volume_{d['station']}_b{d['batch']}", max(0.0, -c27))

        for sname, q in [("IPS", qin), ("DS2", qout["DS2"]), ("DPS3", qout["DPS3"]), ("DS4", qout["DS4"]), ("TS", q5)]:
            if abs(q) > 1e-12:
                _add_violation(violations, f"StationBounds_{sname}", _bounds_violation(q, STATIONS[sname]["qmin"], STATIONS[sname]["qmax"]))

        for p in PIPES:
            q = q_pipe_h[p["name"]]
            _add_violation(violations, f"PipeNegFlow_{p['name']}", max(0.0, -q))
            if abs(q) > 1e-12:
                _add_violation(violations, f"PipeBounds_{p['name']}", _bounds_violation(q, p["qmin"], p["qmax"]))

        pLs: Dict[str, float] = {}
        pLd: Dict[str, float] = {}
        rho_ref = 800.0
        for p in PIPES:
            x0 = xcoord[p["start"]]
            x1 = xcoord[p["end"]]
            d = p["d_mm"] / 1000.0
            L = p["L_km"] * 1000.0
            Q = q_pipe_s[p["name"]]

            frac_s = segment_batch_fractions(x0, x1, x_if[2], x_if[3])
            rho_s, nu_s = mixed_rho_nu(frac_s)
            hf_s = eq32_hl(Q, nu_s, d, L)
            hh_s = max(0.0, STATIONS[p["end"]]["alt"] - STATIONS[p["start"]]["alt"])
            pLs[p["name"]] = eq35_pLs(rho_s * G * hf_s, rho_s * G * hh_s)

            frac_d = segment_batch_fractions(x0, x1, x_next[2], x_next[3])
            rho_d, nu_d = mixed_rho_nu(frac_d)
            hf_d = eq32_hl(Q, nu_d, d, L)
            hh_d = max(0.0, STATIONS[p["end"]]["alt"] - STATIONS[p["start"]]["alt"])
            pLd[p["name"]] = eq36_pLd(rho_d * G * hf_d, rho_d * G * hh_d)

            rho_ref = max(rho_ref, rho_s, rho_d)

        cum_ps = 0.0
        cum_pd = 0.0
        p_required_start_step: Dict[str, float] = {}
        p_required_end_step: Dict[str, float] = {}
        p_available_step: Dict[str, float] = {}
        for p in PIPES:
            cum_ps += pLs[p["name"]]
            cum_pd += pLd[p["name"]]
            pmax = cumulative_pmax_pressure(p["end"], rho_ref)
            p_required_start_step[p["end"]] = cum_ps
            p_required_end_step[p["end"]] = cum_pd
            p_available_step[p["end"]] = pmax
            _add_violation(violations, f"Eq41_pressureStart_{p['end']}", max(0.0, cum_ps - pmax))
            _add_violation(violations, f"Eq42_pressureEnd_{p['end']}", max(0.0, cum_pd - pmax))

        nu_m = {
            2: eq4_nu_mix(BATCH[2]["nu"], BATCH[1]["nu"]),
            3: eq4_nu_mix(BATCH[3]["nu"], BATCH[2]["nu"]),
        }
        cm_new: Dict[int, float] = {}
        for i in [2, 3]:
            d_st = eq7_d(EPS, do[i], d_map)
            q_st = eq9_Qst(do[i], q_pipe_s)
            re_st = eq5_re(EPS, do[i], q_pipe_s, d_map, nu_m[i])
            lst = eq8_Lst(q_st, dt_h, d_st)
            cms = eq11_Cms(cm_prev[i], d_prev[i], d_st)
            leq = eq10_Leq(cms, d_st, re_st)
            da_i_0 = 1.0 if x_if[i] > 0.0 else 0.0
            da_i_J = 1.0 if x_if[i] > xcoord["TS"] else 0.0
            cm_new[i] = max(0.0, eq6_Cm(da_i_0, da_i_J, d_st, lst, leq, re_st, cm_prev[i]))
            d_prev[i] = d_st
        cm_prev = cm_new

        Pst_kwh = eq2_Pst(pLs, pLd, q_pipe_s, dt_h, ETA)
        pst_list.append(Pst_kwh)

        x_if = x_next

        if return_traj:
            traj["t"].append(Tst)
            for i in [1, 2, 3]:
                traj["x_if"][i].append(x_if[i])
            for d in DEMANDS:
                key = (d["station"], d["batch"])
                traj["vout"][f"{key[0]}_b{key[1]}"].append(vout[key])
            traj["flows"].append({"Qin": qin, "Qout": dict(qout), "q_pipe_h": dict(q_pipe_h)})
            traj["Y_energy_kwh"].append(Pst_kwh)
            traj["cm"][2].append(cm_prev[2])
            traj["cm"][3].append(cm_prev[3])
            traj["g_sum"].append(sum(violations.values()))
            for node in NODE_ORDER[1:]:
                traj["p_required_start"][node].append(p_required_start_step.get(node, 0.0))
                traj["p_required_end"][node].append(p_required_end_step.get(node, 0.0))
                traj["p_available_max"][node].append(p_available_step.get(node, 0.0))
            for p in PIPES:
                traj["pL_segment_start"][p["name"]].append(pLs[p["name"]])
                traj["pL_segment_end"][p["name"]].append(pLd[p["name"]])

    F1 = eq3_F1(C1, pst_list)
    dJ = PIPES[-1]["d_mm"] / 1000.0
    F2 = eq12_F2(C2, dJ, cm_prev)
    Y = eq1_Y(F1, F2)

    g_sum = sum(violations.values())
    g_max = max(violations.values()) if violations else 0.0
    penalty = penalty_weight * g_sum

    return BlackBoxResult(
        Y=Y,
        F1=F1,
        F2=F2,
        penalty=penalty,
        g_max=g_max,
        g_sum=g_sum,
        violations=violations,
        traj=traj if return_traj else None,
    )

def _sanitize_name(name: str) -> str:

    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name)

def _require_matplotlib() -> None:
    if plt is None:
        raise RuntimeError(
            "Plotting requires matplotlib with a working NumPy installation. "
            "The physical evaluator can still run without plots."
        ) from _MATPLOTLIB_IMPORT_ERROR

def _plot_simple_series(x: List[float], series: Dict[str, List[float]], *, title: str, ylabel: str, filepath: Path) -> None:

    _require_matplotlib()
    plt.figure(figsize=(10, 5))
    for label, values in series.items():
        plt.plot(x, values, label=label)
    plt.xlabel("Time (h)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filepath, dpi=180)
    plt.close()

def generate_state_plots(result: BlackBoxResult, *, output_dir: Path = DEFAULT_PLOT_DIR, run_name: Optional[str] = None) -> Dict[str, Path]:

    if result.traj is None:
        raise ValueError("result.traj is None. Call blackbox_evaluate(..., return_traj=True) first.")
    _require_matplotlib()

    run_id = _sanitize_name(run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    outdir = output_dir / run_id
    outdir.mkdir(parents=True, exist_ok=True)

    t = result.traj["t"]
    created: Dict[str, Path] = {}

    pressure_series = {}
    for node in NODE_ORDER[1:]:
        pressure_series[f"Req-start {node}"] = [v / 1e6 for v in result.traj["p_required_start"][node]]
        pressure_series[f"Req-end {node}"] = [v / 1e6 for v in result.traj["p_required_end"][node]]
        pressure_series[f"Pmax {node}"] = [v / 1e6 for v in result.traj["p_available_max"][node]]
    created["pressure_all"] = outdir / "pressure_all_nodes.png"
    _plot_simple_series(t, pressure_series, title="Pressure envelope vs time (all nodes)", ylabel="Pressure (MPa)", filepath=created["pressure_all"])

    for node in NODE_ORDER[1:]:
        node_series = {
            "Required start": [v / 1e6 for v in result.traj["p_required_start"][node]],
            "Required end": [v / 1e6 for v in result.traj["p_required_end"][node]],
            "Available max": [v / 1e6 for v in result.traj["p_available_max"][node]],
        }
        created[f"pressure_{node}"] = outdir / f"pressure_{node}.png"
        _plot_simple_series(t, node_series, title=f"Pressure envelope at {node}", ylabel="Pressure (MPa)", filepath=created[f"pressure_{node}"])

    flow_series = {
        "Qin": [row["Qin"] for row in result.traj["flows"]],
        "Qout DS2": [row["Qout"]["DS2"] for row in result.traj["flows"]],
        "Qout DPS3": [row["Qout"]["DPS3"] for row in result.traj["flows"]],
        "Qout DS4": [row["Qout"]["DS4"] for row in result.traj["flows"]],
        "Q to TS": [row["q_pipe_h"]["DS4-TS"] for row in result.traj["flows"]],
    }
    created["flows"] = outdir / "flows.png"
    _plot_simple_series(t, flow_series, title="Inlet / withdrawal / terminal flows", ylabel="Flow (m^3/h)", filepath=created["flows"])

    interface_series = {
        "Batch-1 front": result.traj["x_if"][1],
        "Batch-2 front": result.traj["x_if"][2],
        "Batch-3 front": result.traj["x_if"][3],
    }
    created["interfaces"] = outdir / "interface_positions.png"
    _plot_simple_series(t, interface_series, title="Batch interface coordinates", ylabel="Volume coordinate (m^3)", filepath=created["interfaces"])

    vout_series = {key.replace("_", " "): vals for key, vals in result.traj["vout"].items()}
    created["downloads"] = outdir / "downloaded_volume.png"
    _plot_simple_series(t, vout_series, title="Cumulative downloaded volume", ylabel="Volume (m^3)", filepath=created["downloads"])

    misc_series = {
        "Energy per step": result.traj["Y_energy_kwh"],
        "Violation sum": result.traj["g_sum"],
        "Cm batch-2": result.traj["cm"][2],
        "Cm batch-3": result.traj["cm"][3],
    }
    created["diagnostics"] = outdir / "diagnostics.png"
    _plot_simple_series(t, misc_series, title="Diagnostics", ylabel="Model value", filepath=created["diagnostics"])

    index_file = outdir / "README.txt"
    index_file.write_text(
        "Generated state plots for the pipeline black-box run.\n"
        "pressure_* plots show cumulative required pressure loss to each node and the available maximum pump-pressure envelope.\n"
        "They are feasibility-envelope plots, not full absolute node pressure solved from a detailed hydraulic pressure balance.\n",
        encoding="utf-8",
    )
    created["readme"] = index_file
    return created

def blackbox_evaluate_and_plot(
    U: List[List[float]],
    t0: float,
    dt_h: float,
    *,
    control_order: Tuple[str, ...] = ("Qin", "Qout_DS2", "Qout_DPS3", "Qout_DS4"),
    penalty_weight: float = 1e6,
    output_dir: Path = DEFAULT_PLOT_DIR,
    run_name: Optional[str] = None,
) -> Tuple[BlackBoxResult, Dict[str, Path]]:

    result = blackbox_evaluate(
        U,
        t0,
        dt_h,
        control_order=control_order,
        penalty_weight=penalty_weight,
        return_traj=True,
    )
    plot_files = generate_state_plots(result, output_dir=output_dir, run_name=run_name)
    return result, plot_files

def build_stage_boundaries_from_durations(stage_durations: List[float], *, start_time: float = 0.0) -> List[float]:

    if not stage_durations:
        raise ValueError("stage_durations must be non-empty.")
    boundaries = [float(start_time)]
    t = float(start_time)
    for idx, dur in enumerate(stage_durations, start=1):
        d = float(dur)
        if d <= 0.0:
            raise ValueError(f"stage_durations[{idx - 1}] must be positive, got {dur!r}.")
        t += d
        boundaries.append(t)
    return boundaries

def default_decision_time_windows_from_demands() -> Tuple[Dict[Tuple[str, int], float], Dict[Tuple[str, int], float]]:

    ts_map: Dict[Tuple[str, int], float] = {}
    td_map: Dict[Tuple[str, int], float] = {}
    for d in DEMANDS:
        if d["Vm"] <= 0:
            continue
        if d["Tb"] is None or d["Te"] is None:
            continue
        if d["Te"] <= d["Tb"]:
            continue
        key = (d["station"], d["batch"])
        ts_map[key] = float(d["Tb"])
        td_map[key] = float(d["Te"])
    return ts_map, td_map

def build_U_from_improved_decisions(
    stage_durations: List[float],
    qin_stage: List[float],
    ts_map: Dict[Tuple[str, int], float],
    td_map: Dict[Tuple[str, int], float],
    *,
    start_time: float = 0.0,
) -> Tuple[List[List[float]], List[float], Dict[str, Any]]:

    if len(qin_stage) != len(stage_durations):
        raise ValueError("qin_stage length must match stage_durations length.")

    boundaries = build_stage_boundaries_from_durations(stage_durations, start_time=start_time)
    demand_map = {(d["station"], d["batch"]): d for d in DEMANDS}

    if set(ts_map.keys()) != set(td_map.keys()):
        raise ValueError("ts_map and td_map must have identical keys.")

    qout_task: Dict[Tuple[str, int], float] = {}
    for key in ts_map:
        if key not in demand_map:
            raise ValueError(f"Decision key {key!r} not found in DEMANDS.")
        d = demand_map[key]
        if d["Vm"] <= 0:
            raise ValueError(f"Decision key {key!r} has non-positive demand volume Vm.")
        ts = float(ts_map[key])
        td = float(td_map[key])
        if td <= ts:
            raise ValueError(f"Invalid window for {key!r}: td must be greater than ts.")
        qout_task[key] = float(d["Vm"]) / (td - ts)

    for station in DOWNLOAD_ORDER:
        station_intervals: List[Tuple[float, float, Tuple[str, int]]] = []
        for key in ts_map:
            if key[0] == station:
                station_intervals.append((float(ts_map[key]), float(td_map[key]), key))
        station_intervals.sort(key=lambda x: x[0])
        for i in range(len(station_intervals) - 1):
            cur = station_intervals[i]
            nxt = station_intervals[i + 1]
            if nxt[0] < cur[1] - 1e-9:
                raise ValueError(
                    f"Overlapping windows at {station}: {cur[2]} [{cur[0]}, {cur[1]}) and {nxt[2]} [{nxt[0]}, {nxt[1]})."
                )

    U: List[List[float]] = []
    active_tasks_by_stage: List[List[Tuple[str, int]]] = []
    for st in range(len(stage_durations)):
        Tst = boundaries[st]
        qout_st = {"DS2": 0.0, "DPS3": 0.0, "DS4": 0.0}
        active: List[Tuple[str, int]] = []
        for key, q in qout_task.items():
            station, _batch = key
            ts = float(ts_map[key])
            td = float(td_map[key])
            if ts <= Tst < td:
                qout_st[station] += q
                active.append(key)
        U.append([float(qin_stage[st]), qout_st["DS2"], qout_st["DPS3"], qout_st["DS4"]])
        active_tasks_by_stage.append(active)

    meta = {
        "boundaries": boundaries,
        "qout_task": qout_task,
        "active_tasks_by_stage": active_tasks_by_stage,
    }
    return U, boundaries, meta

def evaluate_with_stage_controls(
    stage_durations: List[float],
    U: List[List[float]],
    *,
    t0: float = 0.0,
    report_path: Path = DEFAULT_REPORT_PATH,
    decision_summary: Optional[Dict[str, Any]] = None,
    penalty_weight: float = 1e6,
) -> BlackBoxResult:

    if len(U) != len(stage_durations):
        raise ValueError("U length must match stage_durations length.")
    for st, row in enumerate(U):
        if len(row) != 4:
            raise ValueError(f"U[{st}] must have 4 controls [Qin,Qout_DS2,Qout_DPS3,Qout_DS4].")

    stage_boundaries = build_stage_boundaries_from_durations(stage_durations, start_time=t0)
    xcoord = build_volume_coordinates()
    d_map = {p["name"]: p["d_mm"] / 1000.0 for p in PIPES}

    x_if = {1: xcoord["TS"], 2: 0.0, 3: -BATCH[2]["inj"]}
    vout = {(d["station"], d["batch"]): 0.0 for d in DEMANDS}
    cm_prev = {2: 0.0, 3: 0.0}
    d_prev = {2: PIPES[0]["d_mm"] / 1000.0, 3: PIPES[0]["d_mm"] / 1000.0}
    pst_list: List[float] = []
    violations: Dict[str, float] = {}

    lines: List[str] = []
    lines.append("Black-Box Physical Model Report (improved decision-variable demo)")
    lines.append("Generated by evaluate_with_stage_controls()")
    lines.append("")
    lines.append("Stage durations and cumulative time")
    lines.append("stage\tduration_h\tcumulative_h\tt0\tt1")
    for st in range(len(stage_durations)):
        st_t0 = stage_boundaries[st]
        st_t1 = stage_boundaries[st + 1]
        dur = stage_durations[st]
        lines.append(f"{st+1}\t{dur:.2f}\t{(st_t1 - stage_boundaries[0]):.2f}\t{st_t0:.2f}\t{st_t1:.2f}")
    if decision_summary is not None:
        qout_task = decision_summary.get("qout_task", {})
        ts_map = decision_summary.get("ts_map", {})
        td_map = decision_summary.get("td_map", {})
        lines.append("")
        lines.append("Improved decision variables")
        lines.append("key\tts\ttd\tqout_i_j")
        for key in sorted(qout_task.keys()):
            lines.append(f"{key[0]}_b{key[1]}\t{ts_map[key]:.2f}\t{td_map[key]:.2f}\t{qout_task[key]:.4f}")
    lines.append("")
    lines.append("stage\tt0\tt1\tQin\tQds2\tQdps3\tQds4\tQ12\tQ23\tQ34\tQ45\tQ5")

    for st in range(len(stage_durations)):
        st_t0 = stage_boundaries[st]
        st_t1 = stage_boundaries[st + 1]
        dt_h = st_t1 - st_t0
        Tst = st_t0

        qin = float(U[st][0])
        qout = {"DS2": float(U[st][1]), "DPS3": float(U[st][2]), "DS4": float(U[st][3])}

        q12 = qin
        q23 = eq28_qd(eq29_qs(q12), qout["DS2"])
        q34 = eq28_qd(eq29_qs(q23), qout["DPS3"])
        q45 = eq28_qd(eq29_qs(q34), qout["DS4"])
        q5 = q45

        q_pipe_h = {"IPS-PS1": q12, "PS1-DS2": q23, "DS2-DPS3": q34, "DPS3-DS4": q45, "DS4-TS": q5}
        q_pipe_s = {kname: max(0.0, v / 3600.0) for kname, v in q_pipe_h.items()}

        da = {i: {} for i in [1, 2, 3]}
        for i in [1, 2, 3]:
            for node in NODE_ORDER[1:]:
                da[i][node] = eq13_da(x_if[i], xcoord[node])

        db = {i: {} for i in [1, 2, 3]}
        for i in [1, 2, 3]:
            for node in DOWNLOAD_ORDER:
                db[i][node] = eq14_db(da[i][node], da[i + 1][node] if (i + 1) in da else 0.0)

        do = {i: {} for i in [1, 2, 3]}
        for i in [1, 2, 3]:
            for p in PIPES:
                da_i_j = da[i][p["end"]]
                if p["start"] == "IPS":
                    da_i_jm1 = 1.0 if x_if[i] > 0.0 else 0.0
                else:
                    da_i_jm1 = da[i][p["start"]]
                do[i][p["name"]] = eq15_do(da_i_j, da_i_jm1)

        x_next = {i: eq20_x_next(x_if[i], qin, da[i], qout, dt_h) for i in [1, 2, 3]}
        for d in DEMANDS:
            key = (d["station"], d["batch"])
            vout[key] = eq24_vout_next(vout[key], db[d["batch"]][d["station"]], qout[d["station"]], dt_h)

        for d in DEMANDS:
            if d["Vm"] <= 0:
                continue
            key = (d["station"], d["batch"])
            if d["Tb"] is not None:
                _add_violation(violations, f"Eq25_start_{d['station']}_b{d['batch']}", max(0.0, -eq25_download_start(d["Tb"], Tst, vout[key])))
            if d["Te"] is not None:
                _add_violation(violations, f"Eq26_end_{d['station']}_b{d['batch']}", max(0.0, -eq26_download_end(Tst, d["Te"], d["Vm"], vout[key])))
            _add_violation(violations, f"Eq27_volume_{d['station']}_b{d['batch']}", max(0.0, -eq27_download_volume(d["Vm"], vout[key])))

        for sname, q in [("IPS", qin), ("DS2", qout["DS2"]), ("DPS3", qout["DPS3"]), ("DS4", qout["DS4"]), ("TS", q5)]:
            if abs(q) > 1e-12:
                _add_violation(violations, f"StationBounds_{sname}", _bounds_violation(q, STATIONS[sname]["qmin"], STATIONS[sname]["qmax"]))

        for p in PIPES:
            q = q_pipe_h[p["name"]]
            _add_violation(violations, f"PipeNegFlow_{p['name']}", max(0.0, -q))
            if abs(q) > 1e-12:
                _add_violation(violations, f"PipeBounds_{p['name']}", _bounds_violation(q, p["qmin"], p["qmax"]))

        pLs: Dict[str, float] = {}
        pLd: Dict[str, float] = {}
        rho_ref = 800.0
        for p in PIPES:
            x0 = xcoord[p["start"]]
            x1 = xcoord[p["end"]]
            d = p["d_mm"] / 1000.0
            L = p["L_km"] * 1000.0
            Q = q_pipe_s[p["name"]]

            frac_s = segment_batch_fractions(x0, x1, x_if[2], x_if[3])
            rho_s, nu_s = mixed_rho_nu(frac_s)
            hf_s = eq32_hl(Q, nu_s, d, L)
            hh_s = max(0.0, STATIONS[p["end"]]["alt"] - STATIONS[p["start"]]["alt"])
            pLs[p["name"]] = eq35_pLs(rho_s * G * hf_s, rho_s * G * hh_s)

            frac_d = segment_batch_fractions(x0, x1, x_next[2], x_next[3])
            rho_d, nu_d = mixed_rho_nu(frac_d)
            hf_d = eq32_hl(Q, nu_d, d, L)
            hh_d = max(0.0, STATIONS[p["end"]]["alt"] - STATIONS[p["start"]]["alt"])
            pLd[p["name"]] = eq36_pLd(rho_d * G * hf_d, rho_d * G * hh_d)

            rho_ref = max(rho_ref, rho_s, rho_d)

        cum_ps = 0.0
        cum_pd = 0.0
        p_required_start_step: Dict[str, float] = {}
        p_required_end_step: Dict[str, float] = {}
        p_available_step: Dict[str, float] = {}
        for p in PIPES:
            cum_ps += pLs[p["name"]]
            cum_pd += pLd[p["name"]]
            pmax = cumulative_pmax_pressure(p["end"], rho_ref)
            p_required_start_step[p["end"]] = cum_ps
            p_required_end_step[p["end"]] = cum_pd
            p_available_step[p["end"]] = pmax
            _add_violation(violations, f"Eq41_pressureStart_{p['end']}", max(0.0, cum_ps - pmax))
            _add_violation(violations, f"Eq42_pressureEnd_{p['end']}", max(0.0, cum_pd - pmax))

        nu_m = {2: eq4_nu_mix(BATCH[2]["nu"], BATCH[1]["nu"]), 3: eq4_nu_mix(BATCH[3]["nu"], BATCH[2]["nu"])}
        cm_new: Dict[int, float] = {}
        for i in [2, 3]:
            d_st = eq7_d(EPS, do[i], d_map)
            q_st = eq9_Qst(do[i], q_pipe_s)
            re_st = eq5_re(EPS, do[i], q_pipe_s, d_map, nu_m[i])
            lst = eq8_Lst(q_st, dt_h, d_st)
            cms = eq11_Cms(cm_prev[i], d_prev[i], d_st)
            leq = eq10_Leq(cms, d_st, re_st)
            da_i_0 = 1.0 if x_if[i] > 0.0 else 0.0
            da_i_J = 1.0 if x_if[i] > xcoord["TS"] else 0.0
            cm_new[i] = max(0.0, eq6_Cm(da_i_0, da_i_J, d_st, lst, leq, re_st, cm_prev[i]))
            d_prev[i] = d_st
        cm_prev = cm_new

        pst_list.append(eq2_Pst(pLs, pLd, q_pipe_s, dt_h, ETA))
        lines.append(f"{st+1}\t{st_t0:.2f}\t{st_t1:.2f}\t{qin:.2f}\t{qout['DS2']:.2f}\t{qout['DPS3']:.2f}\t{qout['DS4']:.2f}\t{q12:.2f}\t{q23:.2f}\t{q34:.2f}\t{q45:.2f}\t{q5:.2f}")

        x_if = x_next

    F1 = eq3_F1(C1, pst_list)
    dJ = PIPES[-1]["d_mm"] / 1000.0
    F2 = eq12_F2(C2, dJ, cm_prev)
    Y = eq1_Y(F1, F2)
    g_sum = sum(violations.values())
    g_max = max(violations.values()) if violations else 0.0
    penalty = penalty_weight * g_sum

    lines.append("")
    lines.append("Objective")
    lines.append(f"F1={F1:.4f}")
    lines.append(f"F2={F2:.4f}")
    lines.append(f"Y ={Y:.4f}")
    lines.append("")
    lines.append("Constraint violations (aggregated magnitudes)")
    if violations:
        for k in sorted(violations.keys()):
            lines.append(f"- {k}: {violations[k]:.6g}")
    else:
        lines.append("- None")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return BlackBoxResult(Y=Y, F1=F1, F2=F2, penalty=penalty, g_max=g_max, g_sum=g_sum, violations=violations, traj=None)

def ordered_positive_demand_tasks() -> List[Tuple[str, int]]:

    station_rank = {s: i for i, s in enumerate(DOWNLOAD_ORDER)}
    tasks: List[Tuple[str, int]] = []
    for d in DEMANDS:
        if d["Vm"] <= 0:
            continue
        if d["Tb"] is None or d["Te"] is None:
            continue
        if d["Te"] <= d["Tb"]:
            continue
        tasks.append((d["station"], int(d["batch"])))
    tasks.sort(key=lambda key: (station_rank.get(key[0], 10**6), key[1]))
    return tasks

def _strictly_increasing(values: List[float], *, name: str) -> None:
    for i in range(len(values) - 1):
        if values[i + 1] <= values[i]:
            raise ValueError(
                f"{name} must be strictly increasing: "
                f"{name}[{i}]={values[i]!r}, {name}[{i+1}]={values[i+1]!r}."
            )

def build_U_from_user_compact_decisions(
    qin_stage: List[float],
    ts_chain: List[float],
    td_end: float,
    *,
    start_time: float = 0.0,
    task_keys: Optional[List[Tuple[str, int]]] = None,
) -> Tuple[List[List[float]], List[float], Dict[str, Any]]:

    n_stage = len(qin_stage)
    if n_stage < 1:
        raise ValueError("qin_stage must be non-empty.")
    if len(ts_chain) != n_stage - 1:
        raise ValueError(
            f"len(ts_chain) must be len(qin_stage)-1. Got len(ts_chain)={len(ts_chain)}, "
            f"len(qin_stage)={n_stage}."
        )

    boundaries = [float(start_time)] + [float(t) for t in ts_chain] + [float(td_end)]
    _strictly_increasing(boundaries, name="boundaries")
    stage_durations = [boundaries[i + 1] - boundaries[i] for i in range(n_stage)]

    if task_keys is None:
        task_keys = ordered_positive_demand_tasks()
    if len(task_keys) != len(ts_chain):
        raise ValueError(
            "For connected compact decisions, len(task_keys) must equal len(ts_chain). "
            f"Got len(task_keys)={len(task_keys)}, len(ts_chain)={len(ts_chain)}."
        )

    ts_map: Dict[Tuple[str, int], float] = {}
    td_map: Dict[Tuple[str, int], float] = {}
    for i, key in enumerate(task_keys):
        ts_map[key] = float(ts_chain[i])
        td_map[key] = float(ts_chain[i + 1]) if i < len(task_keys) - 1 else float(td_end)

    U, _boundaries, meta = build_U_from_improved_decisions(
        stage_durations,
        [float(q) for q in qin_stage],
        ts_map,
        td_map,
        start_time=float(start_time),
    )

    return U, stage_durations, {
        "boundaries": _boundaries,
        "task_keys": task_keys,
        "ts_map": ts_map,
        "td_map": td_map,
        "qout_task": meta["qout_task"],
        "active_tasks_by_stage": meta["active_tasks_by_stage"],
        "decision_count": len(qin_stage) + len(ts_chain) + 1,
    }

def evaluate_with_user_compact_decisions(
    qin_stage: List[float],
    ts_chain: List[float],
    td_end: float,
    *,
    start_time: float = 0.0,
    task_keys: Optional[List[Tuple[str, int]]] = None,
    report_path: Path = DEFAULT_REPORT_PATH,
    penalty_weight: float = 1e6,
) -> Tuple[BlackBoxResult, Dict[str, Any]]:

    U, stage_durations, meta = build_U_from_user_compact_decisions(
        qin_stage,
        ts_chain,
        td_end,
        start_time=start_time,
        task_keys=task_keys,
    )

    result = evaluate_with_stage_controls(
        stage_durations,
        U,
        t0=float(start_time),
        report_path=report_path,
        decision_summary={
            "ts_map": meta["ts_map"],
            "td_map": meta["td_map"],
            "qout_task": meta["qout_task"],
        },
        penalty_weight=penalty_weight,
    )
    return result, meta

def build_U_from_user_stage_starts(
    qin_stage: List[float],
    ts_stage: List[float],
    horizon_end: float,
    *,
    task_keys: Optional[List[Tuple[str, int]]] = None,
) -> Tuple[List[List[float]], List[float], Dict[str, Any]]:

    if len(qin_stage) != len(ts_stage):
        raise ValueError("len(qin_stage) must equal len(ts_stage).")
    if not ts_stage:
        raise ValueError("ts_stage must be non-empty.")
    _strictly_increasing([float(t) for t in ts_stage], name="ts_stage")
    if float(horizon_end) <= float(ts_stage[-1]):
        raise ValueError("horizon_end must be greater than the last ts_stage.")

    n_stage = len(ts_stage)
    stage_durations = [float(ts_stage[i + 1]) - float(ts_stage[i]) for i in range(n_stage - 1)]
    stage_durations.append(float(horizon_end) - float(ts_stage[-1]))

    if task_keys is None:
        task_keys = ordered_positive_demand_tasks()
    if len(task_keys) != n_stage:
        raise ValueError(
            "For this user-rule mode, len(task_keys) must equal number of stages. "
            f"Got len(task_keys)={len(task_keys)}, stages={n_stage}."
        )

    ts_map: Dict[Tuple[str, int], float] = {}
    td_map: Dict[Tuple[str, int], float] = {}
    for i, key in enumerate(task_keys):
        ts_map[key] = float(ts_stage[i])
        td_map[key] = float(ts_stage[i + 1]) if i < n_stage - 1 else float(horizon_end)

    U, boundaries, meta = build_U_from_improved_decisions(
        stage_durations,
        [float(q) for q in qin_stage],
        ts_map,
        td_map,
        start_time=float(ts_stage[0]),
    )

    return U, stage_durations, {
        "boundaries": boundaries,
        "task_keys": task_keys,
        "ts_map": ts_map,
        "td_map": td_map,
        "qout_task": meta["qout_task"],
        "active_tasks_by_stage": meta["active_tasks_by_stage"],
        "decision_count": len(qin_stage) + len(ts_stage),
    }

def main() -> None:
    print(
        "No standalone demo input is enabled in this module.\n"
        "Use evaluate_random_samples.py to run the blackbox with generator outputs only."
    )

if __name__ == "__main__":
    main()
