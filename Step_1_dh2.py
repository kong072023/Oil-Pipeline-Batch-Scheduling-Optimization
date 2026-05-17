
from __future__ import annotations

import contextlib
import io
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pyomo.environ import (
    Binary,
    ConcreteModel,
    Constraint,
    NonNegativeReals,
    Objective,
    RangeSet,
    Reals,
    SolverFactory,
    Var,
    minimize,
    value,
)

BASE_DIR = Path(__file__).resolve().parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
PARENT_DIR = BASE_DIR.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

with contextlib.redirect_stderr(io.StringIO()):
    try:
        from importlib import import_module
        model = import_module("Step_2_blackbox")
    except Exception:
        import blackbox260306_user_aligned as model

TASKS = [
    ("DS2", 1),
    ("DS2", 2),
    ("DS2", 3),
    ("DPS3", 1),
    ("DPS3", 2),
    ("DS4", 1),
]

DELTA_H = 2.0

def _demand_task_map() -> Dict[Tuple[str, int], Dict[str, float]]:
    out: Dict[Tuple[str, int], Dict[str, float]] = {}
    for d in model.DEMANDS:
        if d["Vm"] <= 0 or d["Tb"] is None or d["Te"] is None or d["Te"] <= d["Tb"]:
            continue
        out[(str(d["station"]), int(d["batch"]))] = {
            "Vm": float(d["Vm"]),
            "tb": float(d["Tb"]),
            "te": float(d["Te"]),
        }
    return out

def solve(delta_h: float = DELTA_H) -> Dict[str, Any]:
    demand = _demand_task_map()
    horizon_end = max(
        float(d["Te"]) for d in model.DEMANDS
        if d["Vm"] > 0 and d["Te"] is not None
    )
    slot_count = int(round(horizon_end / delta_h))
    xcoord = model.build_volume_coordinates()

    print(f"delta_h = {delta_h} h,  horizon = {horizon_end} h,  slots = {slot_count}")

    task_info = {}
    for task in TASKS:
        station = task[0]
        d = demand[task]
        qmin = float(model.STATIONS[station]["qmin"])
        qmax = float(model.STATIONS[station]["qmax"])
        t_start_min = int(math.ceil(d["tb"] / delta_h - 1e-9))
        t_end_max = int(math.floor(d["te"] / delta_h + 1e-9))
        min_slots = math.ceil(d["Vm"] / (qmax * delta_h))
        max_slots = min(
            math.floor(d["Vm"] / (qmin * delta_h)),
            t_end_max - t_start_min,
        )
        task_info[task] = {
            "Vm": d["Vm"], "qmin": qmin, "qmax": qmax,
            "t_lo": t_start_min, "t_hi": t_end_max,
            "min_slots": min_slots, "max_slots": max_slots,
            "station": station,
        }
        print(f"  {station}_b{task[1]}: window=[{t_start_min},{t_end_max}], "
              f"slots=[{min_slots},{max_slots}], Vm={d['Vm']:.0f}")

    m = ConcreteModel()
    m.T = RangeSet(0, slot_count - 1)
    m.N = RangeSet(0, slot_count)

    task_slots = {}
    for task in TASKS:
        ti = task_info[task]
        task_slots[task] = list(range(ti["t_lo"], ti["t_hi"]))

    y_idx = [(task, t) for task in TASKS for t in task_slots[task]]
    m.y = Var(y_idx, domain=Binary)
    m.qd = Var(y_idx, domain=NonNegativeReals)

    m.qin = Var(m.T, bounds=(float(model.STATIONS["IPS"]["qmin"]),
                              float(model.STATIONS["IPS"]["qmax"])))

    m.x2 = Var(m.N, domain=Reals)
    m.x3 = Var(m.N, domain=Reals)

    m.s_station = Var(m.T, ["DS2", "DPS3", "DS4", "TS"], domain=NonNegativeReals)
    m.s_pipe_lo = Var(m.T, ["PS1-DS2", "DS2-DPS3", "DPS3-DS4", "DS4-TS"], domain=NonNegativeReals)
    m.s_pipe_hi = Var(m.T, ["PS1-DS2", "DS2-DPS3", "DPS3-DS4", "DS4-TS"], domain=NonNegativeReals)
    m.s_pos = Var(["DS2_b1", "DS2_b2_lo", "DS2_b2_hi", "DS2_b3",
                   "DPS3_b1", "DPS3_b2_lo", "DPS3_b2_hi", "DS4_b1"],
                  domain=NonNegativeReals)
    m.s_cross = Var(["DS2_b2", "DS2_b3", "DPS3_b2"],
                    domain=NonNegativeReals)

    m.x2[0].fix(0.0)
    m.x3[0].fix(-float(model.BATCH[2]["inj"]))

    task_stop_vars = {}

    for task in TASKS:
        ti = task_info[task]
        slots = task_slots[task]

        setattr(m, f"vol_{task[0]}_{task[1]}",
                Constraint(expr=sum(m.qd[task, t] * delta_h for t in slots) == ti["Vm"]))

        for t in slots:
            setattr(m, f"qd_lo_{task[0]}_{task[1]}_{t}",
                    Constraint(expr=m.qd[task, t] >= ti["qmin"] * m.y[task, t]))
            setattr(m, f"qd_hi_{task[0]}_{task[1]}_{t}",
                    Constraint(expr=m.qd[task, t] <= ti["qmax"] * m.y[task, t]))

        u_idx = [(task, t) for t in slots]
        u_var_name = f"u_{task[0]}_{task[1]}"
        u_var = Var(u_idx, domain=Binary)
        setattr(m, u_var_name, u_var)

        for t in slots:
            if t == slots[0]:
                setattr(m, f"udef_{task[0]}_{task[1]}_{t}",
                        Constraint(expr=u_var[task, t] >= m.y[task, t]))
            else:
                setattr(m, f"udef_{task[0]}_{task[1]}_{t}",
                        Constraint(expr=u_var[task, t] >= m.y[task, t] - m.y[task, t - 1]))

        setattr(m, f"onestart_{task[0]}_{task[1]}",
                Constraint(expr=sum(u_var[task, t] for t in slots) <= 1))

        for i in range(1, len(slots) - 1):
            t_prev, t_cur, t_next = slots[i-1], slots[i], slots[i+1]
            setattr(m, f"norestart_{task[0]}_{task[1]}_{t_cur}",
                    Constraint(expr=m.y[task, t_prev] - m.y[task, t_cur] + m.y[task, t_next] <= 1))

        v_idx = [(task, t) for t in slots]
        v_var_name = f"v_{task[0]}_{task[1]}"
        v_var = Var(v_idx, domain=Binary)
        setattr(m, v_var_name, v_var)

        for t in slots:
            if t == slots[-1]:
                setattr(m, f"vdef_a_{task[0]}_{task[1]}_{t}",
                        Constraint(expr=v_var[task, t] >= m.y[task, t]))
                setattr(m, f"vdef_b_{task[0]}_{task[1]}_{t}",
                        Constraint(expr=v_var[task, t] <= m.y[task, t]))
            else:
                setattr(m, f"vdef_a_{task[0]}_{task[1]}_{t}",
                        Constraint(expr=v_var[task, t] >= m.y[task, t] - m.y[task, t + 1]))
                setattr(m, f"vdef_b_{task[0]}_{task[1]}_{t}",
                        Constraint(expr=v_var[task, t] <= m.y[task, t]))
                setattr(m, f"vdef_c_{task[0]}_{task[1]}_{t}",
                        Constraint(expr=v_var[task, t] <= 1 - m.y[task, t + 1]))

        setattr(m, f"onestop_{task[0]}_{task[1]}",
                Constraint(expr=sum(v_var[task, t] for t in slots) == 1))

        task_stop_vars[task] = v_var

        setattr(m, f"minact_{task[0]}_{task[1]}",
                Constraint(expr=sum(m.y[task, t] for t in slots) >= ti["min_slots"]))
        setattr(m, f"maxact_{task[0]}_{task[1]}",
                Constraint(expr=sum(m.y[task, t] for t in slots) <= ti["max_slots"]))

    for station in ["DS2", "DPS3", "DS4"]:
        station_tasks = [task for task in TASKS if task[0] == station]
        for t in range(slot_count):
            terms = []
            for task in station_tasks:
                if t in task_slots[task]:
                    terms.append(m.y[task, t])
            if len(terms) > 1:
                setattr(m, f"nooverlap_{station}_{t}",
                        Constraint(expr=sum(terms) <= 1))

    def qout_station(t, station):
        terms = []
        for task in TASKS:
            if task[0] == station and t in task_slots[task]:
                terms.append(m.qd[task, t])
        return sum(terms) if terms else 0.0

    def w2_vol(t):
        terms = []
        for task in [("DS2", 2), ("DPS3", 2)]:
            if t in task_slots[task]:
                terms.append(m.qd[task, t] * delta_h)
        return sum(terms) if terms else 0.0

    def w3_vol(t):
        task = ("DS2", 3)
        if t in task_slots[task]:
            return m.qd[task, t] * delta_h
        return 0.0

    for t in range(slot_count):
        setattr(m, f"x2dyn_{t}",
                Constraint(expr=m.x2[t+1] == m.x2[t] + delta_h * m.qin[t] - w2_vol(t) - w3_vol(t)))
        setattr(m, f"x3dyn_{t}",
                Constraint(expr=m.x3[t+1] == m.x3[t] + delta_h * m.qin[t] - w3_vol(t)))

    pipe_qmin = {p["name"]: float(p["qmin"]) for p in model.PIPES[1:]}
    pipe_qmax = {p["name"]: float(p["qmax"]) for p in model.PIPES[1:]}
    ts_qmin = float(model.STATIONS["TS"]["qmin"])
    ts_qmax = float(model.STATIONS["TS"]["qmax"])

    for t in range(slot_count):
        qds2 = qout_station(t, "DS2")
        qdps3 = qout_station(t, "DPS3")
        qds4 = qout_station(t, "DS4")
        q23 = m.qin[t] - qds2
        q34 = m.qin[t] - qds2 - qdps3
        q45 = m.qin[t] - qds2 - qdps3 - qds4

        for station, qout_st, qmin_st, qmax_st in [
            ("DS2",  qds2,  float(model.STATIONS["DS2"]["qmin"]),  float(model.STATIONS["DS2"]["qmax"])),
            ("DPS3", qdps3, float(model.STATIONS["DPS3"]["qmin"]), float(model.STATIONS["DPS3"]["qmax"])),
            ("DS4",  qds4,  float(model.STATIONS["DS4"]["qmin"]),  float(model.STATIONS["DS4"]["qmax"])),
        ]:
            act_terms = []
            for task in TASKS:
                if task[0] == station and t in task_slots[task]:
                    act_terms.append(m.y[task, t])
            act = sum(act_terms) if act_terms else 0
            setattr(m, f"{station.lower()}_lo_{t}",
                    Constraint(expr=qout_st + m.s_station[t, station] >= qmin_st * act))
            setattr(m, f"{station.lower()}_hi_{t}",
                    Constraint(expr=qout_st - m.s_station[t, station] <= qmax_st * act))

        setattr(m, f"ts_lo_{t}", Constraint(expr=q45 + m.s_station[t, "TS"] >= ts_qmin))
        setattr(m, f"ts_hi_{t}", Constraint(expr=q45 - m.s_station[t, "TS"] <= ts_qmax))

        setattr(m, f"ps1_lo_{t}", Constraint(expr=q23 + m.s_pipe_lo[t, "PS1-DS2"]   >= pipe_qmin["PS1-DS2"]))
        setattr(m, f"ps1_hi_{t}", Constraint(expr=q23 - m.s_pipe_hi[t, "PS1-DS2"]   <= pipe_qmax["PS1-DS2"]))
        setattr(m, f"p23_lo_{t}", Constraint(expr=q34 + m.s_pipe_lo[t, "DS2-DPS3"]  >= pipe_qmin["DS2-DPS3"]))
        setattr(m, f"p23_hi_{t}", Constraint(expr=q34 - m.s_pipe_hi[t, "DS2-DPS3"]  <= pipe_qmax["DS2-DPS3"]))
        setattr(m, f"p34_lo_{t}", Constraint(expr=q45 + m.s_pipe_lo[t, "DPS3-DS4"]  >= pipe_qmin["DPS3-DS4"]))
        setattr(m, f"p34_hi_{t}", Constraint(expr=q45 - m.s_pipe_hi[t, "DPS3-DS4"]  <= pipe_qmax["DPS3-DS4"]))
        setattr(m, f"p45_lo_{t}", Constraint(expr=q45 + m.s_pipe_lo[t, "DS4-TS"]    >= pipe_qmin["DS4-TS"]))
        setattr(m, f"p45_hi_{t}", Constraint(expr=q45 - m.s_pipe_hi[t, "DS4-TS"]    <= pipe_qmax["DS4-TS"]))

    big_m = xcoord["TS"] + float(model.BATCH[2]["inj"]) + 50000.0

    def _add_pos_constraints(task, pos_key_lo, pos_key_hi, cross_key, station_x):
        counter = [0]
        slots = task_slots[task]
        v_var = task_stop_vars[task]

        for t in slots:
            yt = m.y[task, t]
            for node in [t, t + 1]:
                if task[1] == 1:
                    setattr(m, f"{task[0]}_{task[1]}_pos_{counter[0]}",
                            Constraint(expr=m.x2[node] <= station_x + m.s_pos[pos_key_lo] + big_m * (1 - yt)))
                    counter[0] += 1
                elif task[1] == 2 and task[0] in ("DS2", "DPS3"):
                    setattr(m, f"{task[0]}_{task[1]}_lo_{counter[0]}",
                            Constraint(expr=m.x2[node] + m.s_pos[pos_key_lo] + big_m * (1 - yt) >= station_x))
                    counter[0] += 1
                    setattr(m, f"{task[0]}_{task[1]}_hi_{counter[0]}",
                            Constraint(expr=m.x3[node] <= station_x + m.s_pos[pos_key_hi] + big_m * (1 - yt)))
                    counter[0] += 1
                elif task == ("DS2", 3):
                    setattr(m, f"{task[0]}_{task[1]}_pos_{counter[0]}",
                            Constraint(expr=m.x3[node] + m.s_pos[pos_key_lo] + big_m * (1 - yt) >= station_x))
                    counter[0] += 1

        if cross_key is not None:
            for t in slots:
                vt = v_var[task, t]
                if task[1] == 2 and task[0] in ("DS2", "DPS3"):
                    setattr(m, f"{task[0]}_{task[1]}_cross_{counter[0]}",
                            Constraint(expr=m.x3[t + 1] + m.s_cross[cross_key] + big_m * (1 - vt) >= station_x))
                    counter[0] += 1
                elif task == ("DS2", 3):
                    setattr(m, f"{task[0]}_{task[1]}_cross_{counter[0]}",
                            Constraint(expr=m.x3[t + 1] + m.s_cross[cross_key] + big_m * (1 - vt) >= station_x))
                    counter[0] += 1

    _add_pos_constraints(("DS2",  1), "DS2_b1",    None,        None,      xcoord["DS2"])
    _add_pos_constraints(("DPS3", 1), "DPS3_b1",   None,        None,      xcoord["DPS3"])
    _add_pos_constraints(("DS4",  1), "DS4_b1",    None,        None,      xcoord["DS4"])
    _add_pos_constraints(("DS2",  2), "DS2_b2_lo", "DS2_b2_hi", "DS2_b2",  xcoord["DS2"])
    _add_pos_constraints(("DPS3", 2), "DPS3_b2_lo","DPS3_b2_hi","DPS3_b2", xcoord["DPS3"])
    _add_pos_constraints(("DS2",  3), "DS2_b3",    None,        "DS2_b3",  xcoord["DS2"])

    qin_lo = float(model.STATIONS["IPS"]["qmin"])
    qin_hi = float(model.STATIONS["IPS"]["qmax"])
    qin_range = qin_hi - qin_lo
    m.d_qin = Var(RangeSet(0, slot_count - 2), domain=NonNegativeReals, bounds=(0, qin_range))
    for t in range(slot_count - 1):
        setattr(m, f"dqin_pos_{t}",
                Constraint(expr=m.d_qin[t] >= m.qin[t + 1] - m.qin[t]))
        setattr(m, f"dqin_neg_{t}",
                Constraint(expr=m.d_qin[t] >= m.qin[t] - m.qin[t + 1]))

    d_qd_vars = {}
    for task in TASKS:
        ti = task_info[task]
        slots = task_slots[task]
        qd_range = ti["qmax"] - ti["qmin"]
        for i in range(len(slots) - 1):
            t0, t1 = slots[i], slots[i + 1]
            vname = (task, t0)
            dv = Var(domain=NonNegativeReals, bounds=(0, qd_range))
            setattr(m, f"dqd_{task[0]}_{task[1]}_{t0}", dv)
            d_qd_vars[vname] = dv
            setattr(m, f"dqd_pos_{task[0]}_{task[1]}_{t0}",
                    Constraint(expr=dv >= m.qd[task, t1] - m.qd[task, t0]
                               - ti["qmax"] * (2 - m.y[task, t0] - m.y[task, t1])))
            setattr(m, f"dqd_neg_{task[0]}_{task[1]}_{t0}",
                    Constraint(expr=dv >= m.qd[task, t0] - m.qd[task, t1]
                               - ti["qmax"] * (2 - m.y[task, t0] - m.y[task, t1])))

    SWITCH_PENALTY_QIN = 0.5
    SWITCH_PENALTY_QD = 0.5

    m.obj = Objective(
        expr=1e6 * (
            sum(m.s_station[t, key] for t in m.T for key in ["DS2", "DPS3", "DS4", "TS"])
            + sum(m.s_pipe_lo[t, key] + m.s_pipe_hi[t, key]
                  for t in m.T for key in ["PS1-DS2", "DS2-DPS3", "DPS3-DS4", "DS4-TS"])
            + sum(m.s_pos[key] for key in m.s_pos)
            + sum(m.s_cross[key] for key in m.s_cross)
        )
        + SWITCH_PENALTY_QIN * sum(m.d_qin[t] for t in range(slot_count - 1))
        + SWITCH_PENALTY_QD * sum(dv for dv in d_qd_vars.values()),
        sense=minimize,
    )

    n_binary = sum(1 for v in m.component_data_objects(Var) if v.domain == Binary or v.is_binary())
    n_cont = sum(1 for v in m.component_data_objects(Var) if not (v.domain == Binary or v.is_binary()))
    print(f"\nModel size: ~{n_binary} binary vars, ~{n_cont} continuous vars")

    solver = SolverFactory("gurobi")
    solver.options["MIPGap"] = 0.10
    result = solver.solve(m, tee=True)
    status = str(result.solver.termination_condition).lower()
    print(f"\nSolver status: {result.solver.status} / {result.solver.termination_condition}")

    if "optimal" not in status and "feasible" not in status:
        return {"error": f"Gurobi failed: {status}", "delta_h": delta_h}

    chosen = {}
    for task in TASKS:
        slots = task_slots[task]
        active = [t for t in slots if value(m.y[task, t]) > 0.5]
        if active:
            t_start = active[0]
            t_end = active[-1] + 1
            qout_vals = [value(m.qd[task, t]) for t in active]
            avg_qout = sum(qout_vals) / len(qout_vals)
            chosen[task] = {
                "start_slot": t_start,
                "end_slot": t_end,
                "start_time": t_start * delta_h,
                "end_time": t_end * delta_h,
                "duration_h": len(active) * delta_h,
                "qout_avg": avg_qout,
                "qout_per_slot": qout_vals,
                "active_slots": active,
            }

    qin_vals = [value(m.qin[t]) for t in range(slot_count)]
    x2_vals = [value(m.x2[t]) for t in range(slot_count + 1)]
    x3_vals = [value(m.x3[t]) for t in range(slot_count + 1)]

    slacks: Dict[str, float] = {}
    total_slack = 0.0
    for t in range(slot_count):
        for key in ["DS2", "DPS3", "DS4", "TS"]:
            v = value(m.s_station[t, key])
            if v > 1e-9:
                slacks[f"station_{t}_{key}"] = v
                total_slack += v
        for key in ["PS1-DS2", "DS2-DPS3", "DPS3-DS4", "DS4-TS"]:
            vlo = value(m.s_pipe_lo[t, key])
            vhi = value(m.s_pipe_hi[t, key])
            if vlo > 1e-9:
                slacks[f"pipe_lo_{t}_{key}"] = vlo
                total_slack += vlo
            if vhi > 1e-9:
                slacks[f"pipe_hi_{t}_{key}"] = vhi
                total_slack += vhi
    for key in m.s_pos:
        v = value(m.s_pos[key])
        if v > 1e-9:
            slacks[f"pos_{key}"] = v
            total_slack += v
    for key in m.s_cross:
        v = value(m.s_cross[key])
        if v > 1e-9:
            slacks[f"cross_{key}"] = v
            total_slack += v

    feasible = (total_slack < 1e-6)

    QIN_TOL = 0.5
    breakpoints = set()
    breakpoints.add(0)
    breakpoints.add(slot_count)
    for task in TASKS:
        if task in chosen:
            c = chosen[task]
            breakpoints.add(c["start_slot"])
            breakpoints.add(c["end_slot"])
    for t in range(slot_count - 1):
        if abs(qin_vals[t + 1] - qin_vals[t]) > QIN_TOL:
            breakpoints.add(t + 1)
    breakpoints = sorted(breakpoints)

    stages = []
    for i in range(len(breakpoints) - 1):
        t_start = breakpoints[i]
        t_end = breakpoints[i + 1]
        active_tasks = []
        for task in TASKS:
            if task in chosen:
                c = chosen[task]
                if c["start_slot"] <= t_start and t_end <= c["end_slot"]:
                    stage_slots = [t for t in c["active_slots"] if t_start <= t < t_end]
                    if stage_slots:
                        idx_in_active = [c["active_slots"].index(t) for t in stage_slots]
                        stage_qout = sum(c["qout_per_slot"][j] for j in idx_in_active) / len(idx_in_active)
                    else:
                        stage_qout = c["qout_avg"]
                    active_tasks.append({
                        "task": f"{task[0]}_b{task[1]}",
                        "qout": round(stage_qout, 2),
                    })
        avg_qin = sum(qin_vals[t_start:t_end]) / (t_end - t_start)
        stages.append({
            "stage": i + 1,
            "t_start_h": t_start * delta_h,
            "t_end_h": t_end * delta_h,
            "duration_h": (t_end - t_start) * delta_h,
            "qin": round(avg_qin, 4),
            "active_tasks": active_tasks,
            "x2_start": x2_vals[t_start],
            "x2_end": x2_vals[t_end],
            "x3_start": x3_vals[t_start],
            "x3_end": x3_vals[t_end],
        })

    out = {
        "delta_h": delta_h,
        "slot_count": slot_count,
        "feasible": feasible,
        "total_slack": total_slack,
        "slack_count": len(slacks),
        "slacks": slacks,
        "chosen_tasks": {
            f"{task[0]}_b{task[1]}": chosen[task]
            for task in TASKS if task in chosen
        },
        "stages": stages,
        "qin_per_slot": qin_vals,
        "x2_trajectory": x2_vals,
        "x3_trajectory": x3_vals,
        "xcoord": {k: v for k, v in xcoord.items()},
    }
    return out

def plot_result(result: Dict[str, Any]) -> Optional[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"\nPlot skipped: matplotlib import failed: {exc}")
        return None

    dh = result["delta_h"]
    slots = result["slot_count"]
    ct = result["chosen_tasks"]
    qin = result["qin_per_slot"]
    x2 = result["x2_trajectory"]
    x3 = result["x3_trajectory"]
    xcoord = result["xcoord"]

    t_node = [i * dh for i in range(slots + 1)]
    t_slot = [i * dh for i in range(slots)]

    x2k = [v / 1000.0 for v in x2]
    x3k = [v / 1000.0 for v in x3]
    stk = {k: v / 1000.0 for k, v in xcoord.items()}

    fig, (ax1, ax2) = plt.subplots(
        nrows=2, ncols=1, figsize=(16, 11), sharex=True,
        gridspec_kw=dict(height_ratios=[5, 1.8], hspace=0.10),
    )

    ax1.plot(t_node, x2k, color="blue", linewidth=2, label="x2 (b1/b2 interface)")
    ax1.plot(t_node, x3k, color="red", linewidth=2, label="x3 (b2/b3 interface)")

    station_colors = {
        "IPS": "gray", "PS1": "olive", "DS2": "green",
        "DPS3": "purple", "DS4": "orange", "TS": "brown",
    }
    tmax = t_node[-1]
    for station, ykm in stk.items():
        color = station_colors.get(station, "black")
        ax1.axhline(y=ykm, color=color, linestyle="--", alpha=0.5, linewidth=1)
        ax1.text(tmax + 2, ykm, station, fontsize=9, va="center",
                 color=color, fontweight="bold", clip_on=False)

    bar_height_km = (stk["TS"] - stk["IPS"]) * 0.035
    task_colors = {
        "DS2_b1": "#2ca02c", "DS2_b2": "#98df8a", "DS2_b3": "#006400",
        "DPS3_b1": "#9467bd", "DPS3_b2": "#c5b0d5", "DS4_b1": "#ff7f0e",
    }
    batch_offsets = {
        "DS2_b1": -bar_height_km * 1.3,
        "DS2_b2": 0.0,
        "DS2_b3": bar_height_km * 1.3,
        "DPS3_b1": -bar_height_km * 0.65,
        "DPS3_b2": bar_height_km * 0.65,
        "DS4_b1": 0.0,
    }

    all_qouts = []
    for info in ct.values():
        all_qouts.extend(info.get("qout_per_slot", []))
    if all_qouts:
        global_qmin = min(all_qouts)
        global_qmax = max(all_qouts)
    else:
        global_qmin, global_qmax = 60, 160

    bar_max = bar_height_km
    bar_min = bar_height_km * 0.3

    for name, info in ct.items():
        station = name.rsplit("_", 1)[0]
        if station not in stk:
            continue
        y_station = stk[station]
        y_offset = batch_offsets.get(name, 0.0)
        y_center = y_station + y_offset
        color = task_colors.get(name, "gray")

        qout_vals = info.get("qout_per_slot", [])
        active_slots = info.get("active_slots", [])

        if qout_vals and len(qout_vals) == len(active_slots):
            for idx, t_slot_i in enumerate(active_slots):
                q_val = qout_vals[idx]
                if global_qmax > global_qmin + 1e-6:
                    frac = (q_val - global_qmin) / (global_qmax - global_qmin)
                else:
                    frac = 1.0
                h = bar_min + frac * (bar_max - bar_min)

                t_left = t_slot_i * dh
                t_right = (t_slot_i + 1) * dh
                rect = plt.Rectangle(
                    (t_left, y_center - h / 2), t_right - t_left, h,
                    facecolor=color, edgecolor="black", linewidth=0.5,
                    alpha=0.85, zorder=5,
                )
                ax1.add_patch(rect)

                if dh >= 2:
                    ax1.text(
                        (t_left + t_right) / 2, y_center,
                        f"{q_val:.0f}",
                        ha="center", va="center", fontsize=5,
                        color="white" if name not in ("DS2_b2", "DPS3_b2") else "black",
                        fontweight="bold", zorder=6,
                    )

            t0 = info["start_time"]
            t1 = info["end_time"]
            ax1.text(
                (t0 + t1) / 2, y_center + bar_max / 2 + 0.3,
                name,
                ha="center", va="bottom", fontsize=7,
                fontweight="bold", color=color, zorder=6,
            )
        else:
            t0 = info["start_time"]
            t1 = info["end_time"]
            rect = plt.Rectangle(
                (t0, y_center - bar_height_km / 2), t1 - t0, bar_height_km,
                facecolor=color, edgecolor="black", linewidth=0.7,
                alpha=0.85, zorder=5,
            )
            ax1.add_patch(rect)
            ax1.text(
                (t0 + t1) / 2, y_center,
                f"{name}\nq={info['qout_avg']:.0f}",
                ha="center", va="center", fontsize=7,
                fontweight="bold", color="white", zorder=6,
            )

    ylo = min(min(x3k), stk["IPS"]) - 2
    yhi = max(max(x2k), stk["TS"]) + 4
    ax1.set_ylim(ylo, yhi)
    ax1.set_ylabel("Volume coordinate (×1000 m³)", fontsize=11)

    title = f"Discrete MILP (variable q)  Δh={dh}h"
    if result.get("feasible"):
        title += "  —  FEASIBLE"
    else:
        title += f"  —  slack={result['total_slack']:.4f}"
    ax1.set_title(title, fontsize=13, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.2)

    ax2.step(t_slot, qin, where="post", color="blue", linewidth=1.2)
    ax2.fill_between(t_slot, qin, step="post", alpha=0.1, color="blue")
    ax2.set_xlabel("Time (h)", fontsize=11)
    ax2.set_ylabel("qin (m³/h)", fontsize=11)
    ax2.set_title("Inlet flow rate (IPS)", fontsize=11)
    ax2.grid(True, alpha=0.2)

    out_png = BASE_DIR / "discrete_milp_dh2_varq_merged.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig2, axes = plt.subplots(nrows=3, ncols=1, figsize=(16, 10), sharex=True)
    station_plot_info = [
        ("DS2",  ["DS2_b1", "DS2_b2", "DS2_b3"], "green"),
        ("DPS3", ["DPS3_b1", "DPS3_b2"],          "purple"),
        ("DS4",  ["DS4_b1"],                       "orange"),
    ]

    for ax, (station, task_names, base_color) in zip(axes, station_plot_info):

        total_qout = [0.0] * slots
        for tname in task_names:
            if tname not in ct:
                continue
            info = ct[tname]
            active = info.get("active_slots", [])
            qvals = info.get("qout_per_slot", [])
            task_qout = [0.0] * slots
            for idx, s in enumerate(active):
                if 0 <= s < slots:
                    task_qout[s] = qvals[idx]
                    total_qout[s] += qvals[idx]

            ax.step(t_slot, task_qout, where="post", linewidth=1.2,
                    label=tname, alpha=0.8)

        ax.fill_between(t_slot, total_qout, step="post", alpha=0.15, color=base_color)
        ax.step(t_slot, total_qout, where="post", color=base_color,
                linewidth=2, linestyle="--", label=f"{station} total", alpha=0.6)

        ax.set_ylabel("qout (m³/h)", fontsize=10)
        ax.set_title(f"{station} — Download flow rate", fontsize=11, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.2)

    axes[-1].set_xlabel("Time (h)", fontsize=11)
    fig2.suptitle(f"Per-station download flow rates  Δh={dh}h", fontsize=13, fontweight="bold")
    fig2.tight_layout()

    out_png2 = BASE_DIR / "discrete_milp_dh2_varq_station_qout.png"
    fig2.savefig(out_png2, dpi=150, bbox_inches="tight")
    plt.close(fig2)

    return out_png

def main() -> None:
    result = solve(delta_h=DELTA_H)

    if "error" in result:
        print(f"\nERROR: {result['error']}")
        return

    print("\n" + "=" * 65)
    print(f"  MILP (variable q)  |  Δh = {result['delta_h']} h  |  slots = {result['slot_count']}")
    print("=" * 65)

    print("\nChosen tasks:")
    for tkey, info in result["chosen_tasks"].items():
        qvals = info.get("qout_per_slot", [])
        if qvals and max(qvals) - min(qvals) > 1.0:
            qstr = f"qout={min(qvals):.1f}~{max(qvals):.1f} (avg={info['qout_avg']:.1f})"
        else:
            qstr = f"qout={info['qout_avg']:.2f} (constant)"
        print(f"  {tkey:10s}  start={info['start_time']:7.1f}h  end={info['end_time']:7.1f}h  "
              f"dur={info['duration_h']:6.1f}h  {qstr}")

    print(f"\n{'=' * 65}")
    if result["feasible"]:
        print("  FEASIBLE  (all slacks = 0)")
    else:
        print(f"  INFEASIBLE  (total_slack = {result['total_slack']:.6f},  "
              f"{result['slack_count']} violated constraints)")
        print("\n  Non-zero slacks:")
        for k, v in sorted(result["slacks"].items(), key=lambda x: -x[1]):
            print(f"    {k}: {v:.6f}")
    print("=" * 65)

    print(f"\nStage aggregation: {len(result['stages'])} stages")
    for s in result["stages"]:
        tasks_str = ", ".join(f"{a['task']}(q={a['qout']})" for a in s["active_tasks"]) or "(idle)"
        print(f"  Stage {s['stage']:2d}  [{s['t_start_h']:6.1f} – {s['t_end_h']:6.1f}]h  "
              f"dur={s['duration_h']:5.1f}h  qin={s['qin']:8.2f}  {tasks_str}")

    out_path = BASE_DIR / "discrete_milp_dh2_varq_result.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nResult saved to: {out_path}")

    plot_path = plot_result(result)
    if plot_path is not None:
        print(f"Plot saved to: {plot_path}")
        station_qout_png = BASE_DIR / "discrete_milp_dh2_varq_station_qout.png"
        if station_qout_png.exists():
            print(f"Station qout plot saved to: {station_qout_png}")

if __name__ == "__main__":
    main()
