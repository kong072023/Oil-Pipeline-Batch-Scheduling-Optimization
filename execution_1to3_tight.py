
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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

from Step_1_dh2_tight import solve as milp_solve, plot_result as milp_plot
from Step_3_NLP import (
    solve_nlp_repair,
    verify_with_blackbox,
    plot_comparison as nlp_plot_comparison,
    precompute_hydraulic_params,
)
from plot_pressure import plot_pressure_diagram

def step2_hydraulic_verification(
    milp_result: Dict[str, Any],
) -> Dict[str, Any]:

    dh = milp_result["delta_h"]
    slot_count = milp_result["slot_count"]
    ct = milp_result["chosen_tasks"]
    qin = milp_result["qin_per_slot"]

    U: List[List[float]] = []
    for t in range(slot_count):
        qds2 = qdps3 = qds4 = 0.0
        for tkey, info in ct.items():
            station = tkey.rsplit("_", 1)[0]
            active = info["active_slots"]
            if t in active:
                idx = active.index(t)
                q = info["qout_per_slot"][idx]
                if station == "DS2":
                    qds2 += q
                elif station == "DPS3":
                    qdps3 += q
                elif station == "DS4":
                    qds4 += q
        U.append([qin[t], qds2, qdps3, qds4])

    res = bb.blackbox_evaluate(U, t0=0.0, dt_h=dh, return_traj=True)

    pressure_violations = {k: v for k, v in res.violations.items()
                           if "pressure" in k.lower()}
    other_violations    = {k: v for k, v in res.violations.items()
                           if "pressure" not in k.lower()}

    pressure_feasible = (sum(pressure_violations.values()) < 1e-4)
    all_feasible      = (res.g_sum < 1e-4)

    margins: Dict[str, Dict[str, float]] = {}
    if res.traj:
        for node in ["PS1", "DS2", "DPS3", "DS4", "TS"]:
            peak_req = max(
                max(res.traj["p_required_start"][node]),
                max(res.traj["p_required_end"][node]),
            )
            capacity = max(res.traj["p_available_max"][node])
            margins[node] = {
                "peak_required_MPa": peak_req / 1e6,
                "capacity_MPa":      capacity / 1e6,
                "margin_MPa":        (capacity - peak_req) / 1e6,
                "feasible":          peak_req <= capacity + 1e-2,
            }

    return {
        "Y": res.Y,
        "F1": res.F1,
        "F2": res.F2,
        "g_sum": res.g_sum,
        "g_max": res.g_max,
        "all_feasible": all_feasible,
        "pressure_feasible": pressure_feasible,
        "pressure_violations": pressure_violations,
        "other_violations": other_violations,
        "pressure_margins": margins,
        "traj": res.traj,
    }

def main() -> None:
    t_total_start = time.time()

    print("=" * 70)
    print("  PIPELINE SCHEDULING — TIGHT CASE  (Steps 1 → 2 → 3)")
    print("  (IPS qmin=200, relaxed MILP bounds, tighter windows)")
    print("=" * 70)

    print(f"\n{'─'*70}")
    print("  STEP 1: Solve MILP Scheduling Model  [TIGHT CASE]")
    print(f"{'─'*70}")

    t1 = time.time()
    milp_result = milp_solve()
    t1_elapsed = time.time() - t1

    if "error" in milp_result:
        print(f"\n  ✘ MILP FAILED: {milp_result['error']}")
        return

    ct = milp_result["chosen_tasks"]
    print(f"\n  Step 1 complete  ({t1_elapsed:.1f}s)")
    print(f"  Δh = {milp_result['delta_h']}h,  slots = {milp_result['slot_count']}")
    print(f"  MILP feasible (slacks=0): {milp_result['feasible']}")
    print(f"\n  Schedule:")
    for tkey, info in ct.items():
        qvals = info.get("qout_per_slot", [])
        if qvals and max(qvals) - min(qvals) > 1.0:
            qstr = f"q={min(qvals):.0f}~{max(qvals):.0f}"
        else:
            qstr = f"q={info['qout_avg']:.0f}"
        print(f"    {tkey:10s}  [{info['start_time']:5.0f}h – {info['end_time']:5.0f}h]  "
              f"dur={info['duration_h']:.0f}h  {qstr}")

    milp_json = BASE_DIR / "tight_milp_result.json"
    milp_json.write_text(json.dumps(milp_result, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    print(f"\n  → {milp_json.name}")

    milp_png = milp_plot(milp_result)
    if milp_png:
        print(f"  → {milp_png.name}")

    print(f"\n{'─'*70}")
    print("  STEP 2: Hydraulic Verification (Black-Box)")
    print(f"{'─'*70}")

    t2 = time.time()
    hyd_result = step2_hydraulic_verification(milp_result)
    t2_elapsed = time.time() - t2

    print(f"\n  Step 2 complete  ({t2_elapsed:.1f}s)")
    print(f"  Objective:  Y = {hyd_result['Y']:.2f}  "
          f"(F1={hyd_result['F1']:.2f}, F2={hyd_result['F2']:.2f})")
    print(f"  Total violation:  g_sum = {hyd_result['g_sum']:.6f}")
    print(f"  Pressure feasible:  {hyd_result['pressure_feasible']}")
    print(f"  All constraints feasible:  {hyd_result['all_feasible']}")

    print(f"\n  Pressure margins:")
    print(f"  {'Node':8s}  {'Required':>10s}  {'Capacity':>10s}  {'Margin':>10s}  {'Status':>8s}")
    for node, m in hyd_result["pressure_margins"].items():
        status = "OK" if m["feasible"] else "FAIL"
        print(f"  {node:8s}  {m['peak_required_MPa']:10.3f}  "
              f"{m['capacity_MPa']:10.3f}  {m['margin_MPa']:10.3f}  {status:>8s}")

    if hyd_result["other_violations"]:
        print(f"\n  Other violations (non-pressure):")
        for k, v in sorted(hyd_result["other_violations"].items(), key=lambda x: -x[1]):
            if v > 1e-6:
                print(f"    {k}: {v:.6g}")

    if hyd_result["pressure_violations"]:
        print(f"\n  Pressure violations:")
        for k, v in sorted(hyd_result["pressure_violations"].items(), key=lambda x: -x[1]):
            if v > 1e-6:
                print(f"    {k}: {v:.6g}")

    pressure_png = plot_pressure_diagram(
        hyd_result, milp_result=milp_result,
        title_suffix="MILP schedule — tight case",
        filename="tight_pressure_vs_time.png",
    )
    if pressure_png:
        print(f"  → {pressure_png.name}")

    FEASIBILITY_TOL = 1e-3

    if hyd_result["g_sum"] < FEASIBILITY_TOL:

        print(f"\n  ➤ g_sum = {hyd_result['g_sum']:.6g} < tol = {FEASIBILITY_TOL}")
        print(f"    All constraints satisfied — SKIPPING Step 3 (NLP repair).")

        t_total = time.time() - t_total_start

        print(f"\n{'='*70}")
        print("  EXECUTION SUMMARY  (TIGHT CASE)")
        print(f"{'='*70}")
        print(f"  Step 1 (MILP):          {t1_elapsed:6.1f}s   "
              f"MILP-feasible = {milp_result['feasible']}")
        print(f"  Step 2 (Verification):  {t2_elapsed:6.1f}s   "
              f"Pressure-feasible = {hyd_result['pressure_feasible']}")
        print(f"  Step 3 (NLP Repair):    SKIPPED (already feasible)")
        print(f"  Total:                  {t_total:6.1f}s")
        print(f"\n  ✔ ACCEPT — MILP schedule is already hydraulically feasible.")
        print(f"    No NLP repair or further iteration needed.")
        print(f"\n  Output files:")
        print(f"    {milp_json.name}")
        if milp_png:
            print(f"    {milp_png.name}")
        if pressure_png:
            print(f"    {pressure_png.name}")
        print(f"{'='*70}")
        return

    print(f"\n  ➤ g_sum = {hyd_result['g_sum']:.6g} ≥ tol = {FEASIBILITY_TOL}")
    print(f"    Constraints VIOLATED — proceeding to Step 3 (NLP repair).")

    print(f"\n{'─'*70}")
    print("  STEP 3: NLP Flow Repair (Continuous Adjustment)")
    print(f"{'─'*70}")

    from Step_1_dh2_tight import STATIONS_TIGHT, PIPES_TIGHT
    _orig_S = bb.STATIONS
    _orig_P = bb.PIPES
    bb.STATIONS = STATIONS_TIGHT
    bb.PIPES    = PIPES_TIGHT

    t3 = time.time()
    try:
        repair = solve_nlp_repair(milp_result)
    finally:
        bb.STATIONS = _orig_S
        bb.PIPES    = _orig_P
    t3_elapsed = time.time() - t3

    if "error" in repair:
        print(f"\n  ✘ NLP REPAIR FAILED: {repair['error']}")
        return

    repair["delta_h"]           = milp_result["delta_h"]
    repair["slot_count"]        = milp_result["slot_count"]
    repair["milp_qin"]          = milp_result["qin_per_slot"]
    repair["milp_chosen_tasks"] = milp_result["chosen_tasks"]
    repair["feasible"]          = repair["total_pressure_slack"] < 1e-4

    print(f"\n  Step 3 complete  ({t3_elapsed:.1f}s,  solver: {repair.get('solver','?')})")
    print(f"  Hydraulically feasible:  {repair['feasible']}")
    print(f"  Pressure slack total:    {repair['total_pressure_slack']:.6f}")
    print(f"  # pressure violations:   {len(repair['pressure_slack_detail'])}")

    qin_dev = max(abs(a - b) for a, b in
                  zip(repair["qin_repaired"], milp_result["qin_per_slot"]))
    print(f"  qin max deviation:       {qin_dev:.4f} m³/h")

    if repair["pressure_slack_detail"]:
        print(f"\n  Top pressure slacks:")
        for k, v in sorted(repair["pressure_slack_detail"].items(),
                           key=lambda x: -x[1])[:10]:
            print(f"    {k}: {v:.6f}")

    nlp_json = BASE_DIR / "tight_nlp_repair_result.json"
    save = {k: v for k, v in repair.items() if k != "milp_chosen_tasks"}
    nlp_json.write_text(json.dumps(save, ensure_ascii=False, indent=2, default=str),
                        encoding="utf-8")
    print(f"\n  → {nlp_json.name}")

    print(f"\n  {'─'*50}")
    print("  Re-verification: repaired flows → black-box")
    print(f"  {'─'*50}")
    bb_result = verify_with_blackbox(repair)

    nlp_png = nlp_plot_comparison(repair, bb_result)
    if nlp_png:
        print(f"\n  → {nlp_png.name}")

    t_total = time.time() - t_total_start

    print(f"\n{'='*70}")
    print("  EXECUTION SUMMARY  (TIGHT CASE)")
    print(f"{'='*70}")
    print(f"  Step 1 (MILP):          {t1_elapsed:6.1f}s   "
          f"MILP-feasible = {milp_result['feasible']}")
    print(f"  Step 2 (Verification):  {t2_elapsed:6.1f}s   "
          f"Pressure-feasible = {hyd_result['pressure_feasible']}")
    print(f"  Step 3 (NLP Repair):    {t3_elapsed:6.1f}s   "
          f"Post-repair feasible = {repair['feasible']}")
    print(f"  Total:                  {t_total:6.1f}s")

    bb_milp = bb_result["milp_bb"]
    bb_rep  = bb_result["repaired_bb"]
    print(f"\n  Black-box objective:  MILP = {bb_milp['Y']:.2f},  "
          f"Repaired = {bb_rep['Y']:.2f}")
    print(f"  Black-box g_sum:      MILP = {bb_milp['g_sum']:.6f},  "
          f"Repaired = {bb_rep['g_sum']:.6f}")

    if repair["feasible"]:
        print(f"\n  ✔ ACCEPT — schedule is hydraulically feasible after NLP repair.")
        print(f"    No further iteration needed (Step 5/6 skipped).")
    else:
        print(f"\n  ✘ INFEASIBLE — pressure violations remain after NLP repair.")
        print(f"    Next: Step 5 (generate repair cuts) → Step 6 (re-solve MILP).")

    print(f"\n  Output files:")
    print(f"    {milp_json.name}")
    if milp_png:
        print(f"    {milp_png.name}")
    if pressure_png:
        print(f"    {pressure_png.name}")
    print(f"    {nlp_json.name}")
    if nlp_png:
        print(f"    {nlp_png.name}")
    print(f"{'='*70}")

if __name__ == "__main__":
    main()
