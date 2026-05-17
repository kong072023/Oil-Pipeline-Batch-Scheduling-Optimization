
from __future__ import annotations

import contextlib
import io
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
PARENT_DIR = BASE_DIR.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

with contextlib.redirect_stderr(io.StringIO()):
    from importlib import import_module
    bb = import_module("Step_2_blackbox")

BETA    = bb.BETA
M_EXP   = bb.M_EXP
G       = bb.G
PIPES   = bb.PIPES
STATIONS = bb.STATIONS
BATCH   = bb.BATCH

PIPE_NAMES = [p["name"] for p in PIPES]
NODE_NAMES = [p["end"] for p in PIPES]

PUMP_HMAX = {
    "PS1":  STATIONS["IPS"]["hmax"],
    "DS2":  STATIONS["IPS"]["hmax"] + STATIONS["PS1"]["hmax"],
    "DPS3": STATIONS["IPS"]["hmax"] + STATIONS["PS1"]["hmax"],
    "DS4":  STATIONS["IPS"]["hmax"] + STATIONS["PS1"]["hmax"] + STATIONS["DPS3"]["hmax"],
    "TS":   STATIONS["IPS"]["hmax"] + STATIONS["PS1"]["hmax"] + STATIONS["DPS3"]["hmax"],
}

_PIPE_SUBTRACT = {
    "IPS-PS1":  [],
    "PS1-DS2":  ["DS2"],
    "DS2-DPS3": ["DS2", "DPS3"],
    "DPS3-DS4": ["DS2", "DPS3", "DS4"],
    "DS4-TS":   ["DS2", "DPS3", "DS4"],
}

W_PRESSURE  = 1e6
W_DEVIATION = 1.0

N_BREAKPOINTS = 50
Q_H_MAX_PWL   = 320.0

def load_milp_result(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))

def _demand_volumes() -> Dict[str, float]:
    out = {}
    for d in bb.DEMANDS:
        if d["Vm"] > 0 and d["Tb"] is not None:
            out[f"{d['station']}_b{d['batch']}"] = float(d["Vm"])
    return out

def precompute_hydraulic_params(
    x2_traj: List[float],
    x3_traj: List[float],
    slot_count: int,
) -> Tuple[Dict, float]:

    xcoord = bb.build_volume_coordinates()
    params: Dict[Tuple[str, int], Dict[str, float]] = {}
    rho_ref = 800.0

    for t in range(slot_count):
        for p in PIPES:
            x0_p = xcoord[p["start"]]
            x1_p = xcoord[p["end"]]
            d_m  = p["d_mm"] / 1000.0
            L_m  = p["L_km"] * 1000.0
            elev = max(0.0, STATIONS[p["end"]]["alt"] - STATIONS[p["start"]]["alt"])

            frac_s = bb.segment_batch_fractions(x0_p, x1_p, x2_traj[t], x3_traj[t])
            rho_s, nu_s = bb.mixed_rho_nu(frac_s)

            frac_e = bb.segment_batch_fractions(x0_p, x1_p, x2_traj[t + 1], x3_traj[t + 1])
            rho_e, nu_e = bb.mixed_rho_nu(frac_e)

            rho_ref = max(rho_ref, rho_s, rho_e)

            coeff_s = BETA * (nu_s ** M_EXP) * L_m / (d_m ** (5.0 - M_EXP))
            coeff_e = BETA * (nu_e ** M_EXP) * L_m / (d_m ** (5.0 - M_EXP))

            params[(p["name"], t)] = {
                "rho_s": rho_s, "rho_e": rho_e,
                "coeff_s": coeff_s, "coeff_e": coeff_e,
                "elev_Pa_s": rho_s * G * elev,
                "elev_Pa_e": rho_e * G * elev,
            }

    return params, rho_ref

def _build_pwl_breakpoints(n_pts: int = N_BREAKPOINTS, q_max: float = Q_H_MAX_PWL):

    Q_pts  = [q_max * i / (n_pts - 1) for i in range(n_pts)]
    phi_pts = [(q / 3600.0) ** 1.75 for q in Q_pts]
    return Q_pts, phi_pts

def _solve_gurobi_pwl(
    milp_result: Dict, hyd: Dict, rho_ref: float,
    active_map: Dict[str, List[int]],
    qd_star: Dict[Tuple[str, int], float],
    demand_vol: Dict[str, float],
    *,
    w_pressure: float,
    w_deviation: float,
) -> Dict[str, Any]:
    from pyomo.environ import (
        ConcreteModel, Constraint, NonNegativeReals, Objective,
        Set, Var, minimize, value as pyoval, SolverFactory,
    )
    from pyomo.core import Piecewise

    dh         = milp_result["delta_h"]
    slot_count = milp_result["slot_count"]
    qin_star   = milp_result["qin_per_slot"]
    pump_Pa    = {node: rho_ref * G * h for node, h in PUMP_HMAX.items()}
    T          = range(slot_count)

    qin_lo = float(STATIONS["IPS"]["qmin"])
    qin_hi = float(STATIONS["IPS"]["qmax"])

    pipe_qmin = {p["name"]: float(p["qmin"]) for p in PIPES}
    pipe_qmax = {p["name"]: float(p["qmax"]) for p in PIPES}

    Q_pts, phi_pts = _build_pwl_breakpoints()

    m = ConcreteModel("NLP_Flow_Repair_Gurobi")

    m.qin = Var(T, bounds=(qin_lo, qin_hi))
    for t in T:
        m.qin[t].value = qin_star[t]

    qd_idx = []
    for tkey, active in sorted(active_map.items()):
        for t in active:
            qd_idx.append((tkey, t))

    m.qd = Var(qd_idx, domain=NonNegativeReals)
    for k in qd_idx:
        station = k[0].rsplit("_", 1)[0]
        m.qd[k].setlb(float(STATIONS[station]["qmin"]))
        m.qd[k].setub(float(STATIONS[station]["qmax"]))
        m.qd[k].value = qd_star.get(k, 100.0)

    slack_idx = [(node, t) for node in NODE_NAMES for t in T]
    m.sp_s = Var(slack_idx, domain=NonNegativeReals)
    m.sp_e = Var(slack_idx, domain=NonNegativeReals)

    _sa: Dict[Tuple[str, int], List] = {}
    for k in qd_idx:
        station = k[0].rsplit("_", 1)[0]
        _sa.setdefault((station, k[1]), []).append(k)

    def qout_station(t, station):
        keys = _sa.get((station, t), [])
        return sum(m.qd[kk] for kk in keys) if keys else 0.0

    def pipe_flow_expr(t, pn):
        r = m.qin[t]
        for st in _PIPE_SUBTRACT[pn]:
            r = r - qout_station(t, st)
        return r

    for tkey, active in active_map.items():
        if tkey in demand_vol:
            setattr(m, f"vol_{tkey}",
                    Constraint(expr=sum(m.qd[tkey, t] * dh for t in active)
                               == demand_vol[tkey]))

    ps_list = [(pn, t) for pn in PIPE_NAMES for t in T]
    m.PS = Set(initialize=ps_list)

    m.Q_pipe = Var(m.PS, bounds=(0, Q_H_MAX_PWL))
    phi_ub = (Q_H_MAX_PWL / 3600.0) ** 1.75
    m.phi = Var(m.PS, bounds=(0, phi_ub))

    cnt = [0]
    for (pn, t) in ps_list:
        setattr(m, f"Qlnk_{cnt[0]}",
                Constraint(expr=m.Q_pipe[pn, t] == pipe_flow_expr(t, pn)))
        cnt[0] += 1

    cnt[0] = 0
    for (pn, t) in ps_list:
        setattr(m, f"Qlo_{cnt[0]}",
                Constraint(expr=m.Q_pipe[pn, t] >= pipe_qmin[pn]))
        setattr(m, f"Qhi_{cnt[0]}",
                Constraint(expr=m.Q_pipe[pn, t] <= pipe_qmax[pn]))
        cnt[0] += 1

    for (pn, t) in ps_list:
        Q_init = qin_star[t]
        for st in _PIPE_SUBTRACT[pn]:
            for kk in _sa.get((st, t), []):
                Q_init -= qd_star.get(kk, 0.0)
        Q_init = max(0.0, min(Q_init, Q_H_MAX_PWL))
        m.Q_pipe[pn, t].value = Q_init
        m.phi[pn, t].value = (Q_init / 3600.0) ** 1.75

    m.pw = Piecewise(
        m.PS,
        m.phi, m.Q_pipe,
        pw_pts=Q_pts,
        f_rule=phi_pts,
        pw_constr_type="EQ",
        pw_repn="SOS2",
    )

    ts_qmin = float(STATIONS["TS"]["qmin"])
    ts_qmax = float(STATIONS["TS"]["qmax"])
    for t in T:
        setattr(m, f"ts_lo_{t}",
                Constraint(expr=m.Q_pipe["DS4-TS", t] >= ts_qmin))
        setattr(m, f"ts_hi_{t}",
                Constraint(expr=m.Q_pipe["DS4-TS", t] <= ts_qmax))

    for t in T:
        cum_s = 0.0
        cum_e = 0.0
        for p in PIPES:
            hp = hyd[(p["name"], t)]
            phi_v = m.phi[p["name"], t]

            pL_s = hp["rho_s"] * G * hp["coeff_s"] * phi_v + hp["elev_Pa_s"]
            pL_e = hp["rho_e"] * G * hp["coeff_e"] * phi_v + hp["elev_Pa_e"]

            cum_s += pL_s
            cum_e += pL_e

            node = p["end"]
            cap = pump_Pa[node]
            setattr(m, f"ps_{node}_{t}",
                    Constraint(expr=cum_s <= cap + m.sp_s[node, t]))
            setattr(m, f"pe_{node}_{t}",
                    Constraint(expr=cum_e <= cap + m.sp_e[node, t]))

    slack_term = sum(m.sp_s[k] + m.sp_e[k] for k in slack_idx)
    qin_dev  = sum((m.qin[t] - qin_star[t]) ** 2 for t in T)
    qd_dev   = sum((m.qd[k] - qd_star.get(k, 0.0)) ** 2 for k in qd_idx)

    m.obj = Objective(
        expr=w_pressure * slack_term + w_deviation * (qin_dev + qd_dev),
        sense=minimize,
    )

    n_v = sum(1 for _ in m.component_data_objects(Var))
    n_c = sum(1 for _ in m.component_data_objects(Constraint, active=True))
    print(f"  Model: {n_v} vars, {n_c} constraints, {len(ps_list)} SOS2 sets")
    print(f"  PWL: {len(Q_pts)} breakpoints, Q ∈ [0, {Q_H_MAX_PWL}]")

    solver = SolverFactory("gurobi")
    solver.options["MIPGap"] = 0.001
    solver.options["TimeLimit"] = 300
    res = solver.solve(m, tee=True)
    status = str(res.solver.termination_condition).lower()
    print(f"  Gurobi: {res.solver.status} / {res.solver.termination_condition}")

    if not any(k in status for k in ("optimal", "feasible")):
        return {"error": f"Gurobi failed: {status}"}

    qin_rep = [pyoval(m.qin[t]) for t in T]
    qd_rep = {}
    for tkey, active in active_map.items():
        qvals = [pyoval(m.qd[tkey, t]) for t in active]
        qd_rep[tkey] = {"active_slots": active, "qout_per_slot": qvals,
                        "qout_avg": sum(qvals) / len(qvals) if qvals else 0.0}

    total_ps = sum(pyoval(m.sp_s[k]) + pyoval(m.sp_e[k]) for k in slack_idx)
    ps_detail = {}
    for k in slack_idx:
        vs = pyoval(m.sp_s[k])
        ve = pyoval(m.sp_e[k])
        if vs > 1e-6:
            ps_detail[f"start_{k[0]}_t{k[1]}"] = vs
        if ve > 1e-6:
            ps_detail[f"end_{k[0]}_t{k[1]}"] = ve

    return {
        "qin_repaired": qin_rep, "qd_repaired": qd_rep,
        "total_pressure_slack": total_ps,
        "pressure_slack_detail": ps_detail,
        "solver": "gurobi_pwl",
    }

def _solve_ipopt(
    milp_result: Dict, hyd: Dict, rho_ref: float,
    active_map: Dict[str, List[int]],
    qd_star: Dict[Tuple[str, int], float],
    demand_vol: Dict[str, float],
    *,
    w_pressure: float,
    w_deviation: float,
) -> Dict[str, Any]:
    from pyomo.environ import (
        ConcreteModel, Constraint, NonNegativeReals, Objective,
        Var, minimize, value as pyoval, SolverFactory,
    )

    dh         = milp_result["delta_h"]
    slot_count = milp_result["slot_count"]
    qin_star   = milp_result["qin_per_slot"]
    pump_Pa    = {node: rho_ref * G * h for node, h in PUMP_HMAX.items()}
    T          = range(slot_count)

    qin_lo = float(STATIONS["IPS"]["qmin"])
    qin_hi = float(STATIONS["IPS"]["qmax"])
    pipe_qmin = {p["name"]: float(p["qmin"]) for p in PIPES}
    pipe_qmax = {p["name"]: float(p["qmax"]) for p in PIPES}

    m = ConcreteModel("NLP_Flow_Repair_IPOPT")

    m.qin = Var(T, bounds=(qin_lo, qin_hi))
    for t in T:
        m.qin[t].value = qin_star[t]

    qd_idx = []
    for tkey, active in sorted(active_map.items()):
        for t in active:
            qd_idx.append((tkey, t))

    m.qd = Var(qd_idx, domain=NonNegativeReals)
    for k in qd_idx:
        station = k[0].rsplit("_", 1)[0]
        m.qd[k].setlb(float(STATIONS[station]["qmin"]))
        m.qd[k].setub(float(STATIONS[station]["qmax"]))
        m.qd[k].value = qd_star.get(k, 100.0)

    slack_idx = [(node, t) for node in NODE_NAMES for t in T]
    m.sp_s = Var(slack_idx, domain=NonNegativeReals)
    m.sp_e = Var(slack_idx, domain=NonNegativeReals)

    _sa: Dict[Tuple[str, int], List] = {}
    for k in qd_idx:
        station = k[0].rsplit("_", 1)[0]
        _sa.setdefault((station, k[1]), []).append(k)

    def qout_station(t, station):
        keys = _sa.get((station, t), [])
        return sum(m.qd[kk] for kk in keys) if keys else 0.0

    def pipe_flow_expr(t, pn):
        r = m.qin[t]
        for st in _PIPE_SUBTRACT[pn]:
            r = r - qout_station(t, st)
        return r

    for tkey, active in active_map.items():
        if tkey in demand_vol:
            setattr(m, f"vol_{tkey}",
                    Constraint(expr=sum(m.qd[tkey, t] * dh for t in active)
                               == demand_vol[tkey]))

    cnt = [0]
    for t in T:
        for p in PIPES:
            Q_h = pipe_flow_expr(t, p["name"])
            setattr(m, f"plb_{cnt[0]}",
                    Constraint(expr=Q_h >= pipe_qmin[p["name"]]))
            setattr(m, f"pub_{cnt[0]}",
                    Constraint(expr=Q_h <= pipe_qmax[p["name"]]))
            cnt[0] += 1

    ts_qmin = float(STATIONS["TS"]["qmin"])
    ts_qmax = float(STATIONS["TS"]["qmax"])
    for t in T:
        Q_ts = pipe_flow_expr(t, "DS4-TS")
        setattr(m, f"ts_lo_{t}", Constraint(expr=Q_ts >= ts_qmin))
        setattr(m, f"ts_hi_{t}", Constraint(expr=Q_ts <= ts_qmax))

    EPS_Q = 1.0 / 3600.0
    for t in T:
        cum_s = 0.0
        cum_e = 0.0
        for p in PIPES:
            hp = hyd[(p["name"], t)]
            Q_s = pipe_flow_expr(t, p["name"]) / 3600.0
            hl_s = hp["coeff_s"] * (Q_s + EPS_Q) ** 1.75
            hl_e = hp["coeff_e"] * (Q_s + EPS_Q) ** 1.75
            cum_s += hp["rho_s"] * G * hl_s + hp["elev_Pa_s"]
            cum_e += hp["rho_e"] * G * hl_e + hp["elev_Pa_e"]
            node = p["end"]
            cap  = pump_Pa[node]
            setattr(m, f"ps_{node}_{t}",
                    Constraint(expr=cum_s <= cap + m.sp_s[node, t]))
            setattr(m, f"pe_{node}_{t}",
                    Constraint(expr=cum_e <= cap + m.sp_e[node, t]))

    slack_term = sum(m.sp_s[k] + m.sp_e[k] for k in slack_idx)
    qin_dev  = sum((m.qin[t] - qin_star[t]) ** 2 for t in T)
    qd_dev   = sum((m.qd[k] - qd_star.get(k, 0.0)) ** 2 for k in qd_idx)
    m.obj = Objective(
        expr=w_pressure * slack_term + w_deviation * (qin_dev + qd_dev),
        sense=minimize,
    )

    solver = SolverFactory("ipopt")
    solver.options["max_iter"] = 5000
    solver.options["tol"] = 1e-6
    n_v = sum(1 for _ in m.component_data_objects(Var))
    n_c = sum(1 for _ in m.component_data_objects(Constraint, active=True))
    print(f"  Model: {n_v} vars, {n_c} constraints  →  IPOPT …")
    res = solver.solve(m, tee=True)
    status = str(res.solver.termination_condition).lower()
    print(f"  IPOPT: {res.solver.status} / {res.solver.termination_condition}")

    if not any(k in status for k in ("optimal", "feasible", "locallyoptimal")):
        return {"error": f"IPOPT failed: {status}"}

    qin_rep = [pyoval(m.qin[t]) for t in T]
    qd_rep = {}
    for tkey, active in active_map.items():
        qvals = [pyoval(m.qd[tkey, t]) for t in active]
        qd_rep[tkey] = {"active_slots": active, "qout_per_slot": qvals,
                        "qout_avg": sum(qvals) / len(qvals) if qvals else 0.0}
    total_ps = sum(pyoval(m.sp_s[k]) + pyoval(m.sp_e[k]) for k in slack_idx)
    ps_detail = {}
    for k in slack_idx:
        vs, ve = pyoval(m.sp_s[k]), pyoval(m.sp_e[k])
        if vs > 1e-6: ps_detail[f"start_{k[0]}_t{k[1]}"] = vs
        if ve > 1e-6: ps_detail[f"end_{k[0]}_t{k[1]}"]   = ve

    return {"qin_repaired": qin_rep, "qd_repaired": qd_rep,
            "total_pressure_slack": total_ps,
            "pressure_slack_detail": ps_detail, "solver": "ipopt"}

def solve_nlp_repair(
    milp_result: Dict[str, Any],
    *,
    solver_name: str = "ipopt",
    w_pressure: float = W_PRESSURE,
    w_deviation: float = W_DEVIATION,
) -> Dict[str, Any]:

    dh = milp_result["delta_h"]
    slot_count = milp_result["slot_count"]
    ct = milp_result["chosen_tasks"]
    qin_star = milp_result["qin_per_slot"]
    x2_star = milp_result["x2_trajectory"]
    x3_star = milp_result["x3_trajectory"]

    hyd, rho_ref = precompute_hydraulic_params(x2_star, x3_star, slot_count)

    active_map: Dict[str, List[int]] = {}
    qd_star_map: Dict[Tuple[str, int], float] = {}
    for tkey, info in ct.items():
        active_map[tkey] = info["active_slots"]
        for idx, t in enumerate(info["active_slots"]):
            qd_star_map[(tkey, t)] = info["qout_per_slot"][idx]

    demand_vol = _demand_volumes()

    print(f"\n{'='*65}")
    print(f"  Step 3 — NLP Flow Repair  |  Δh={dh}h  |  slots={slot_count}")
    print(f"  rho_ref = {rho_ref:.1f} kg/m³,  tasks = {list(active_map.keys())}")
    print(f"{'='*65}")

    common = dict(
        milp_result=milp_result, hyd=hyd, rho_ref=rho_ref,
        active_map=active_map, qd_star=qd_star_map, demand_vol=demand_vol,
        w_pressure=w_pressure, w_deviation=w_deviation,
    )

    if solver_name in ("ipopt", "auto"):
        try:
            from pyomo.environ import SolverFactory
            sf = SolverFactory("ipopt")
            if sf.available():
                print("\n  → Using IPOPT (smooth NLP, exact Q^1.75)")
                return _solve_ipopt(**common)
            else:
                print("  IPOPT not found.")
        except ImportError:
            print("  Pyomo not installed.")
        if solver_name == "ipopt":
            return {"error": "IPOPT not available."}

    if solver_name in ("gurobi", "auto"):
        try:
            from pyomo.environ import SolverFactory
            sf = SolverFactory("gurobi")
            if sf.available():
                print("\n  → Gurobi available — using PWL + SOS2 approximation")
                return _solve_gurobi_pwl(**common)
            else:
                print("  Gurobi not found.")
        except ImportError:
            pass
        if solver_name == "gurobi":
            return {"error": "Gurobi not available."}

    return {"error": "No solver available. Install IPOPT or Gurobi."}

def verify_with_blackbox(repair_result: Dict[str, Any]) -> Dict[str, Any]:
    dh = repair_result["delta_h"]
    slot_count = repair_result["slot_count"]
    qin_rep = repair_result["qin_repaired"]
    qd_rep  = repair_result["qd_repaired"]
    qin_milp = repair_result["milp_qin"]
    ct_milp  = repair_result["milp_chosen_tasks"]

    def _build_U(qin_list, qd_info):
        U = []
        for t in range(slot_count):
            qds2 = qdps3 = qds4 = 0.0
            for tkey, info in qd_info.items():
                station = tkey.rsplit("_", 1)[0]
                active = info["active_slots"]
                if t in active:
                    idx = active.index(t)
                    q = info["qout_per_slot"][idx]
                    if station == "DS2":    qds2  += q
                    elif station == "DPS3": qdps3 += q
                    elif station == "DS4":  qds4  += q
            U.append([qin_list[t], qds2, qdps3, qds4])
        return U

    milp_qd = {k: {"active_slots": v["active_slots"],
                    "qout_per_slot": v["qout_per_slot"]}
                for k, v in ct_milp.items()}
    U_milp = _build_U(qin_milp, milp_qd)
    U_rep  = _build_U(qin_rep,  qd_rep)

    res_milp = bb.blackbox_evaluate(U_milp, t0=0.0, dt_h=dh, return_traj=True)
    res_rep  = bb.blackbox_evaluate(U_rep,  t0=0.0, dt_h=dh, return_traj=True)

    print(f"\n{'='*65}")
    print("  Black-box Verification:  MILP  vs  NLP-repaired")
    print(f"{'='*65}")
    print(f"  {'':30s}  {'MILP':>12s}  {'Repaired':>12s}")
    print(f"  {'Y (objective)':30s}  {res_milp.Y:12.2f}  {res_rep.Y:12.2f}")
    print(f"  {'F1 (energy)':30s}  {res_milp.F1:12.2f}  {res_rep.F1:12.2f}")
    print(f"  {'F2 (mixing)':30s}  {res_milp.F2:12.2f}  {res_rep.F2:12.2f}")
    print(f"  {'g_sum (violation)':30s}  {res_milp.g_sum:12.6f}  {res_rep.g_sum:12.6f}")
    print(f"  {'g_max':30s}  {res_milp.g_max:12.6f}  {res_rep.g_max:12.6f}")
    print(f"  {'# violations':30s}  {len(res_milp.violations):12d}  {len(res_rep.violations):12d}")

    if res_rep.violations:
        print(f"\n  Remaining violations:")
        for k, v in sorted(res_rep.violations.items(), key=lambda x: -x[1])[:15]:
            flag = "  ← PRESSURE" if "pressure" in k.lower() else ""
            print(f"    {k}: {v:.6g}{flag}")

    if res_milp.traj and res_rep.traj:
        print(f"\n  Peak pressure (MPa):")
        print(f"  {'Node':8s}  {'MILP':>10s}  {'Repaired':>10s}  {'Capacity':>10s}  {'Status':>10s}")
        for node in NODE_NAMES:
            mp = max(max(res_milp.traj["p_required_start"][node]),
                     max(res_milp.traj["p_required_end"][node])) / 1e6
            rp = max(max(res_rep.traj["p_required_start"][node]),
                     max(res_rep.traj["p_required_end"][node])) / 1e6
            ca = max(res_milp.traj["p_available_max"][node]) / 1e6
            ok = "OK" if rp <= ca + 0.01 else "VIOLATION"
            print(f"  {node:8s}  {mp:10.3f}  {rp:10.3f}  {ca:10.3f}  {ok:>10s}")

    return {
        "milp_bb":      {"Y": res_milp.Y, "g_sum": res_milp.g_sum,
                         "violations": res_milp.violations},
        "repaired_bb":  {"Y": res_rep.Y,  "g_sum": res_rep.g_sum,
                         "violations": res_rep.violations},
        "milp_traj":    res_milp.traj,
        "repaired_traj": res_rep.traj,
    }

def plot_comparison(repair_result: Dict, bb_result: Dict) -> Optional[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    dh = repair_result["delta_h"]
    T  = repair_result["slot_count"]
    ts = [i * dh for i in range(T)]

    fig, axes = plt.subplots(3, 1, figsize=(16, 14), sharex=True)

    ax = axes[0]
    ax.step(ts, repair_result["milp_qin"], where="post", color="blue",
            lw=1.5, label="MILP", alpha=0.7)
    ax.step(ts, repair_result["qin_repaired"], where="post", color="red",
            lw=1.5, ls="--", label="Repaired")
    ax.set_ylabel("qin (m³/h)"); ax.set_title("Inlet flow", fontweight="bold")
    ax.legend(); ax.grid(True, alpha=0.2)

    ax = axes[1]
    ct = repair_result["milp_chosen_tasks"]
    qdr = repair_result["qd_repaired"]
    cols = ["#2ca02c","#98df8a","#006400","#9467bd","#c5b0d5","#ff7f0e"]
    for i, (tk, info) in enumerate(ct.items()):
        qm = [0.0]*T; qr = [0.0]*T
        for j, s in enumerate(info["active_slots"]): qm[s] = info["qout_per_slot"][j]
        if tk in qdr:
            for j, s in enumerate(qdr[tk]["active_slots"]): qr[s] = qdr[tk]["qout_per_slot"][j]
        c = cols[i % len(cols)]
        ax.step(ts, qm, where="post", color=c, lw=1, alpha=0.5, label=f"{tk} MILP")
        ax.step(ts, qr, where="post", color=c, lw=1.5, ls="--", label=f"{tk} rep")
    ax.set_ylabel("qd (m³/h)"); ax.set_title("Download flows", fontweight="bold")
    ax.legend(fontsize=7, ncol=3); ax.grid(True, alpha=0.2)

    ax = axes[2]
    mt, rt = bb_result.get("milp_traj"), bb_result.get("repaired_traj")
    if mt and rt:
        tt = mt["t"]
        for nd, c in [("DS2","green"),("DPS3","purple"),("DS4","orange"),("TS","brown")]:
            ax.plot(tt, [v/1e6 for v in mt["p_required_start"][nd]], color=c, alpha=0.4, lw=1, label=f"{nd} MILP")
            ax.plot(tt, [v/1e6 for v in rt["p_required_start"][nd]], color=c, lw=1.5, ls="--", label=f"{nd} rep")
            ax.plot(tt, [v/1e6 for v in mt["p_available_max"][nd]],  color=c, lw=0.8, ls=":", alpha=0.5)
    ax.set_xlabel("Time (h)"); ax.set_ylabel("Pressure (MPa)")
    ax.set_title("Cumulative pressure vs pump capacity", fontweight="bold")
    ax.legend(fontsize=7, ncol=4); ax.grid(True, alpha=0.2)

    tag = "FEASIBLE" if repair_result["feasible"] else f"slack={repair_result['total_pressure_slack']:.4f}"
    fig.suptitle(f"NLP Flow Repair — Δh={dh}h — {tag}", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out = BASE_DIR / "nlp_flow_repair_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out

def main() -> None:
    if len(sys.argv) > 1:
        milp_json = Path(sys.argv[1])
    else:
        candidates = [
            BASE_DIR / "discrete_milp_dh2_varq_result.json",
            BASE_DIR.parent / "20260424" / "discrete_milp_dh2_varq_result.json",
        ]
        milp_json = next((c for c in candidates if c.exists()), None)
        if milp_json is None:
            print("ERROR: MILP result JSON not found.")
            sys.exit(1)

    print(f"Loading: {milp_json}")
    milp = load_milp_result(milp_json)
    print(f"MILP: Δh={milp['delta_h']}h, slots={milp['slot_count']}, "
          f"MILP-feasible={milp['feasible']}")

    repair = solve_nlp_repair(milp)
    if "error" in repair:
        print(f"\nERROR: {repair['error']}")
        return

    repair["delta_h"]    = milp["delta_h"]
    repair["slot_count"] = milp["slot_count"]
    repair["milp_qin"]   = milp["qin_per_slot"]
    repair["milp_chosen_tasks"] = milp["chosen_tasks"]
    repair["feasible"]   = repair["total_pressure_slack"] < 1e-4

    print(f"\n{'='*65}")
    print(f"  NLP Repair Summary  (solver: {repair.get('solver','?')})")
    print(f"{'='*65}")
    print(f"  Hydraulically feasible:  {repair['feasible']}")
    print(f"  Pressure slack total:    {repair['total_pressure_slack']:.6f}")
    print(f"  # pressure violations:   {len(repair['pressure_slack_detail'])}")
    qin_dev = max(abs(a - b) for a, b in zip(repair["qin_repaired"], milp["qin_per_slot"]))
    print(f"  qin max deviation:       {qin_dev:.4f} m³/h")

    if repair["pressure_slack_detail"]:
        print(f"\n  Top slacks:")
        for k, v in sorted(repair["pressure_slack_detail"].items(), key=lambda x: -x[1])[:15]:
            print(f"    {k}: {v:.6f}")

    out_json = BASE_DIR / "nlp_flow_repair_result.json"
    save = {k: v for k, v in repair.items() if k != "milp_chosen_tasks"}
    out_json.write_text(json.dumps(save, ensure_ascii=False, indent=2, default=str),
                        encoding="utf-8")
    print(f"\n  Result → {out_json}")

    print("\n--- Black-box verification (Step 4) ---")
    bb_res = verify_with_blackbox(repair)

    png = plot_comparison(repair, bb_res)
    if png:
        print(f"\n  Plot → {png}")

if __name__ == "__main__":
    main()
