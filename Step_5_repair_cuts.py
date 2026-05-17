
from __future__ import annotations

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

import contextlib, io
with contextlib.redirect_stderr(io.StringIO()):
    from importlib import import_module
    bb = import_module("Step_2_blackbox")

G = bb.G
BETA = bb.BETA

def _nogood_cut(milp_result: Dict[str, Any]) -> Dict[str, Any]:

    ct = milp_result["chosen_tasks"]
    slot_count = milp_result["slot_count"]

    y_ones: List[Tuple[str, int]] = []
    y_zeros: List[Tuple[str, int]] = []

    for tkey, info in ct.items():
        station, batch = tkey.rsplit("_", 1)
        task_tuple_str = f"('{station}', {batch})"

        window_slots = set(range(info.get("t_lo", 0),
                                 info.get("t_hi", slot_count)))
        active_set = set(info["active_slots"])

        for t in active_set:
            y_ones.append((tkey, t))
        for t in window_slots - active_set:
            y_zeros.append((tkey, t))

    return {
        "type": "nogood",
        "y_ones": y_ones,
        "y_zeros": y_zeros,
        "description": (
            f"No-good cut: exclude current schedule "
            f"(|y=1|={len(y_ones)}, |y=0|={len(y_zeros)})"
        ),
    }

def _pressure_sensitivity_cuts(
    milp_result: Dict[str, Any],
    nlp_repair: Dict[str, Any],
    hyd_result: Dict[str, Any],
    *,
    slack_tol: float = 1e-4,
) -> List[Dict[str, Any]]:

    dh = milp_result["delta_h"]
    slot_count = milp_result["slot_count"]

    ps_detail = nlp_repair.get("pressure_slack_detail", {})
    if not ps_detail:
        return []

    qin_rep = nlp_repair["qin_repaired"]
    qd_rep = nlp_repair["qd_repaired"]

    pipe_list = bb.PIPES
    node_order = bb.NODE_ORDER

    PUMP_HMAX = {"PS1": 740, "DS2": 2300, "DPS3": 2300, "DS4": 3820, "TS": 3820}

    cuts = []

    for key, slack_val in sorted(ps_detail.items(), key=lambda x: -x[1]):
        if slack_val < slack_tol:
            continue

        parts = key.split("_")
        se = parts[0]
        node = parts[1]
        t = int(parts[2][1:])

        pipe_chain = []
        for p in pipe_list:
            pipe_chain.append(p)
            if p["end"] == node:
                break

        _PIPE_SUBTRACT = {
            "IPS-PS1": [],
            "PS1-DS2": [],
            "DS2-DPS3": ["DS2"],
            "DPS3-DS4": ["DS2", "DPS3"],
            "DS4-TS":   ["DS2", "DPS3", "DS4"],
        }

        def _qout_at(station, t_slot):
            total = 0.0
            for tkey, info in qd_rep.items():
                if tkey.rsplit("_", 1)[0] == station:
                    if t_slot in info["active_slots"]:
                        idx = info["active_slots"].index(t_slot)
                        total += info["qout_per_slot"][idx]
            return total

        sensitivities = []
        total_loss_Pa = 0.0

        for p in pipe_chain:
            Q_h = qin_rep[t]
            for st in _PIPE_SUBTRACT[p["name"]]:
                Q_h -= _qout_at(st, t)
            Q_m3s = Q_h / 3600.0

            L_m = p["L_km"] * 1000.0
            d_m = p["d_mm"] / 1000.0

            nu_avg = 5e-6
            coeff = BETA * nu_avg**0.25 * L_m / d_m**4.75

            eps_q = 1.0 / 3600.0
            Q_safe = max(Q_m3s, eps_q)
            f_val = coeff * Q_safe**1.75
            f_prime = 1.75 * coeff * Q_safe**0.75

            rho_ref = 800.0
            loss_Pa = rho_ref * G * f_val

            sensitivities.append({
                "pipe": p["name"],
                "Q_m3h": Q_h,
                "Q_m3s": Q_m3s,
                "hl_m": f_val,
                "dhl_dQ_s": f_prime,
                "dhl_dQ_h": f_prime / 3600,
            })
            total_loss_Pa += loss_Pa

        pump_cap_m = PUMP_HMAX.get(node, 0)
        pump_cap_Pa = rho_ref * G * pump_cap_m
        margin_Pa = pump_cap_Pa - total_loss_Pa

        cuts.append({
            "type": "benders_pressure",
            "node": node,
            "slot": t,
            "start_or_end": se,
            "slack_Pa": slack_val,
            "margin_Pa": margin_Pa,
            "sensitivities": sensitivities,
            "description": (
                f"Pressure cut at {node} t={t} ({se}): "
                f"slack={slack_val:.1f} Pa, "
                f"total_loss≈{total_loss_Pa/1e6:.3f} MPa vs "
                f"cap={pump_cap_Pa/1e6:.3f} MPa"
            ),
            "cut_rhs": pump_cap_m,
            "linearised_lhs": (
                f"Σ_pipe [hl*(pipe) + dhl/dQ*(pipe) · (Q(pipe) - Q*(pipe))] "
                f"≤ {pump_cap_m:.0f} m"
            ),
        })

    return cuts

def _window_shift_recommendations(
    milp_result: Dict[str, Any],
    nlp_repair: Dict[str, Any],
    hyd_result: Dict[str, Any],
) -> List[Dict[str, Any]]:

    dh = milp_result["delta_h"]
    slot_count = milp_result["slot_count"]
    ct = milp_result["chosen_tasks"]
    ps_detail = nlp_repair.get("pressure_slack_detail", {})

    if not ps_detail:
        return []

    slot_slack: Dict[int, float] = {}
    for key, val in ps_detail.items():
        parts = key.split("_")
        t = int(parts[2][1:])
        slot_slack[t] = slot_slack.get(t, 0) + val

    worst_slots = sorted(slot_slack.items(), key=lambda x: -x[1])[:5]
    worst_slot_set = {t for t, _ in worst_slots}

    recommendations = []

    for tkey, info in ct.items():
        active_set = set(info["active_slots"])
        overlap = active_set & worst_slot_set

        if not overlap:
            continue

        overlap_slack = sum(slot_slack.get(t, 0) for t in overlap)

        station = tkey.rsplit("_", 1)[0]
        batch = int(tkey.rsplit("_", 1)[1])

        for d in bb.DEMANDS:
            if d["station"] == station and d["batch"] == batch:
                tb_orig = d["Tb"]
                te_orig = d["Te"]
                break
        else:
            tb_orig = te_orig = None

        t_start = min(info["active_slots"]) * dh
        t_end = (max(info["active_slots"]) + 1) * dh
        dur_h = len(info["active_slots"]) * dh

        worst_t = max(overlap, key=lambda t: slot_slack.get(t, 0))
        mid_active = (min(info["active_slots"]) + max(info["active_slots"])) / 2

        if worst_t >= mid_active:
            shift_dir = "earlier"
            shift_amount = (worst_t - min(info["active_slots"]) + 1) * dh
        else:
            shift_dir = "later"
            shift_amount = (max(info["active_slots"]) - worst_t + 1) * dh

        recommendations.append({
            "type": "window_shift",
            "task": tkey,
            "station": station,
            "batch": batch,
            "current_start_h": t_start,
            "current_end_h": t_end,
            "duration_h": dur_h,
            "original_window": (tb_orig, te_orig),
            "overlap_slots": sorted(overlap),
            "overlap_slack_total": overlap_slack,
            "suggested_shift": shift_dir,
            "suggested_shift_h": shift_amount,
            "description": (
                f"Task {tkey}: active [{t_start:.0f}h–{t_end:.0f}h] "
                f"overlaps {len(overlap)} high-pressure slots "
                f"(slack={overlap_slack:.0f} Pa). "
                f"Suggest shifting {shift_dir} by ~{shift_amount:.0f}h."
            ),
        })

    recommendations.sort(key=lambda r: -r["overlap_slack_total"])
    return recommendations

def generate_cuts(
    milp_result: Dict[str, Any],
    nlp_repair: Dict[str, Any],
    hyd_result: Dict[str, Any],
    *,
    slack_tol: float = 1e-4,
) -> Dict[str, Any]:

    print(f"\n{'='*65}")
    print("  Step 5 — Repair Cut Generation")
    print(f"{'='*65}")

    nogood = _nogood_cut(milp_result)
    print(f"\n  {nogood['description']}")

    benders = _pressure_sensitivity_cuts(
        milp_result, nlp_repair, hyd_result, slack_tol=slack_tol
    )
    print(f"\n  Benders/OA pressure cuts: {len(benders)}")
    for c in benders[:5]:
        print(f"    {c['description']}")

    shifts = _window_shift_recommendations(milp_result, nlp_repair, hyd_result)
    print(f"\n  Window shift recommendations: {len(shifts)}")
    for s in shifts:
        print(f"    {s['description']}")

    total_cuts = 1 + len(benders) + len(shifts)
    summary = (
        f"Generated {total_cuts} cuts: "
        f"1 no-good, {len(benders)} Benders pressure, "
        f"{len(shifts)} window-shift recommendations."
    )
    print(f"\n  {summary}")
    print(f"{'='*65}")

    return {
        "nogood": nogood,
        "benders": benders,
        "window_shifts": shifts,
        "summary": summary,
    }

def apply_window_shifts(
    demands: List[Dict],
    shifts: List[Dict[str, Any]],
    *,
    max_shift_h: float = 20.0,
) -> List[Dict]:

    import copy
    new_demands = copy.deepcopy(demands)

    for s in shifts:
        station = s["station"]
        batch = s["batch"]
        direction = s["suggested_shift"]
        amount = min(s["suggested_shift_h"], max_shift_h)

        for d in new_demands:
            if d["station"] == station and d["batch"] == batch:
                if d["Tb"] is None or d["Te"] is None:
                    continue
                if direction == "earlier":
                    d["Tb"] = max(0.0, d["Tb"] - amount)
                    d["Te"] = max(d["Tb"] + amount, d["Te"] - amount)
                else:
                    d["Tb"] = d["Tb"] + amount
                    d["Te"] = d["Te"] + amount
                print(f"  Shifted {station}_b{batch} {direction} by {amount:.0f}h → "
                      f"[{d['Tb']:.0f}h, {d['Te']:.0f}h]")
                break

    return new_demands

if __name__ == "__main__":
    import json

    base = Path(__file__).resolve().parent

    milp_f = base / "tight_milp_result.json"
    nlp_f  = base / "tight_nlp_repair_result.json"

    if not milp_f.exists() or not nlp_f.exists():
        print("Run execution_1to3_tight.py first to generate result files.")
        sys.exit(1)

    milp = json.loads(milp_f.read_text(encoding="utf-8"))
    nlp  = json.loads(nlp_f.read_text(encoding="utf-8"))

    hyd = {"pressure_margins": {}, "traj": None}

    cuts = generate_cuts(milp, nlp, hyd)
    out = base / "tight_repair_cuts.json"

    save = {
        "nogood": cuts["nogood"],
        "benders_count": len(cuts["benders"]),
        "benders_top5": [
            {k: v for k, v in c.items() if k != "sensitivities"}
            for c in cuts["benders"][:5]
        ],
        "window_shifts": cuts["window_shifts"],
        "summary": cuts["summary"],
    }
    out.write_text(json.dumps(save, indent=2, ensure_ascii=False, default=str),
                   encoding="utf-8")
    print(f"\nSaved → {out.name}")
