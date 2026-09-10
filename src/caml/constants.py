UNSTABLE = 0
STABLE = 1

RUNSTRING_COL = "runstring"
LABEL_COL = "charline_stability"
MASS_COLS = ["m1", "m2", "m3"]

BASE_FEATURES = [
    "a1", "e1", "i1", "Omega1", "omega1", "M1",
    "a2", "e2", "i2", "Omega2", "omega2", "M2",
    "a3", "e3", "i3", "Omega3", "omega3", "M3",
]
REPORT_TEMPORAL_FEATURES = BASE_FEATURES + ["megno", "lyapunov"]

WINDOW_SIZE = 128
YEARS_PER_TIMESTEP = 100
STABILITY_THRESHOLD = 0.897767
UNSTABILITY_THRESHOLD = 1.0 - STABILITY_THRESHOLD
MEGNO_THRESHOLD = 3.0
