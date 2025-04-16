"""
@file slam_core.py
@brief High-level SLAM orchestrator that unifies ICP, EKF, and pose management.

Responsibilities:
- Listen to outputs from EKFPredictor and EKFCorrector
- Manage map representation (if building global map)
- Possibly handle loop closure or place recognition modules
"""
