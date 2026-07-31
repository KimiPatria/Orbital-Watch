"""Differential-drag avoidance campaign planning.

Ground segment only. The planner emits a drag-area schedule; how a
spacecraft physically achieves a commanded frontal area is the flight
software's problem and lives in another repository. `contract.py` defines
the interface between the two.
"""
