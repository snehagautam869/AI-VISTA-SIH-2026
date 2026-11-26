"""
AI-VISTA: Closed-Loop Camera Control Package
Problem Statement: SIH26169 (Smart India Hackathon 2026)
Step 7A: Closed-Loop Automatic Camera Control.

Contains the generic PIDController and the visual-servo ServoController
that converts sensor-space tracking error into VirtualCamera pan/tilt
correction commands.

This package has NO dependency on src.simulation, src.detection,
src.camera, src.disturbances, src.evaluation, or src.validation.
It operates strictly on scalar/tuple inputs supplied by the caller.
"""
