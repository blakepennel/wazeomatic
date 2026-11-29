import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("eval_vehicle", ROOT / "tools" / "eval_vehicle.py")
ev = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ev
_spec.loader.exec_module(ev)


def test_police_calls_lists_one_class_over_the_floor_highest_first():
    names = ["bdd_a_0.jpg", "bdd_b_1.jpg", "oc_c_0.jpg", "pol_d.jpg", "bdd_e_2.jpg"]
    y = np.array([1, 1, 1, 3, 1])                       # 1 civilian, 3 police
    p = np.array([0.81, 0.97, 0.79, 0.99, 0.85])
    assert ev.police_calls(names, y, p, 1, 0.8) == [["bdd_b_1.jpg", 0.97], ["bdd_e_2.jpg", 0.85],
                                                    ["bdd_a_0.jpg", 0.81]]
    assert ev.police_calls(names, y, p, 1, 0.85) == [["bdd_b_1.jpg", 0.97], ["bdd_e_2.jpg", 0.85]]
    assert ev.police_calls(names, y, p, 3, 0.8) == [["pol_d.jpg", 0.99]]
    assert ev.police_calls(names, y, p, 1, 0.99) == []
