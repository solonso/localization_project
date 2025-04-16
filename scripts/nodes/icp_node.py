"""
@file icp_node.py
@brief Implements ICP alignment to refine robot pose given consecutive sensor frames.

Responsibilities:
- Subscribe to or receive processed 2D or 3D cloud data
- Run Iterative Closest Point to compute the transform between scans
- Publish or return the transformation for pose updates (e.g., to EKF)
"""
