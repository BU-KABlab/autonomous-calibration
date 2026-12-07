"""Autonomous print-parameter calibration on BEAR.

Closed loop: suggest parameters -> write slicer config -> submit a BEAR request
(STL_Mode 15) -> wait for the post-print photo -> crop and score it against a
reference photo -> update the Gaussian-process model -> suggest again.
"""

__version__ = "0.1.0"
