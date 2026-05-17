
from __future__ import annotations

import copy
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
PARENT_DIR = BASE_DIR.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

from Step_1_dh2 import solve as _orig_solve, plot_result
import Step_2_blackbox as _bb

STATIONS_TIGHT = copy.deepcopy(_bb.STATIONS)
STATIONS_TIGHT["IPS"].update({"qmin": 200.0, "qmax": 320.0})
STATIONS_TIGHT["DS2"].update({"qmax": 190.0})
STATIONS_TIGHT["DPS3"].update({"qmax": 190.0})
STATIONS_TIGHT["DS4"].update({"qmax": 190.0})
STATIONS_TIGHT["TS"].update({"qmax": 250.0})

PIPES_TIGHT = copy.deepcopy(_bb.PIPES)
_PIPE_QMAX = {
    "IPS-PS1":   320.0,
    "PS1-DS2":   320.0,
    "DS2-DPS3":  320.0,
    "DPS3-DS4":  320.0,
    "DS4-TS":    250.0,
}
for _p in PIPES_TIGHT:
    if _p["name"] in _PIPE_QMAX:
        _p["qmax"] = _PIPE_QMAX[_p["name"]]

DEMANDS_TIGHT = copy.deepcopy(_bb.DEMANDS)
_WINDOW = {

    ("DS2",  1):  {"Tb":   0.0, "Te":  72.0},
    ("DS2",  2):  {"Tb": 110.0, "Te": 155.0},
    ("DS2",  3):  {"Tb": 155.0, "Te": 250.0},
    ("DPS3", 1):  {"Tb":  50.0, "Te": 115.0},
    ("DPS3", 2):  {"Tb": 120.0, "Te": 210.0},
    ("DS4",  1):  {"Tb":   0.0, "Te": 160.0},
}
for _d in DEMANDS_TIGHT:
    _key = (_d["station"], _d["batch"])
    if _key in _WINDOW:
        _d.update(_WINDOW[_key])

DELTA_H = 2.0

def solve(delta_h: float = DELTA_H):

    orig_S = _bb.STATIONS
    orig_D = _bb.DEMANDS
    orig_P = _bb.PIPES

    _bb.STATIONS = STATIONS_TIGHT
    _bb.DEMANDS  = DEMANDS_TIGHT
    _bb.PIPES    = PIPES_TIGHT
    try:
        result = _orig_solve(delta_h)
    finally:
        _bb.STATIONS = orig_S
        _bb.DEMANDS  = orig_D
        _bb.PIPES    = orig_P

    return result

def main() -> None:
    import json

    result = solve()
    if "error" in result:
        print(f"MILP FAILED: {result['error']}")
        return

    print(f"\nTight-case MILP solved:  feasible={result['feasible']},  "
          f"slots={result['slot_count']}")
    for tkey, info in result["chosen_tasks"].items():
        print(f"  {tkey:10s}  [{info['start_time']:.0f}h – {info['end_time']:.0f}h]  "
              f"q_avg={info['qout_avg']:.1f}")

    out = BASE_DIR / "tight_milp_result.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved → {out.name}")

    png = plot_result(result)
    if png:
        print(f"Plot  → {png.name}")

if __name__ == "__main__":
    main()
