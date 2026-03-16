"""Shared geometry helpers."""

import numpy as np


def plane_normal_from_angle(theta: float) -> np.ndarray:
    """Return the normal vector for a vertical cutting plane at angle theta.

    The plane contains the Z-axis and has its normal perpendicular to the
    radial direction at angle theta.  Normal points in the
    [-sin(theta), cos(theta), 0] direction.
    """
    return np.array([-np.sin(theta), np.cos(theta), 0.0])


def rib_local_axes(theta: float):
    """Return (u_axis, v_axis) for projecting 3D points into a rib's 2D frame.

    u_axis  – radial direction [cos θ, sin θ, 0]  (horizontal in rib)
    v_axis  – vertical [0, 0, 1]                    (vertical in rib)
    """
    u = np.array([np.cos(theta), np.sin(theta), 0.0])
    v = np.array([0.0, 0.0, 1.0])
    return u, v


def project_to_rib_frame(points_3d: np.ndarray, theta: float) -> np.ndarray:
    """Project Nx3 points onto the rib-local 2D coordinate system.

    Returns Nx2 array where column 0 = radial distance (u) and column 1 = height (v=z).
    """
    u_axis, _ = rib_local_axes(theta)
    u_vals = points_3d[:, :3] @ u_axis  # dot product with radial direction
    v_vals = points_3d[:, 2]            # z coordinate
    return np.column_stack([u_vals, v_vals])


def rib_local_to_world(u: np.ndarray, v: np.ndarray, w: np.ndarray, theta: float):
    """Convert rib-local coordinates (u, v, w) to world (x, y, z).

    u = radial position, v = height, w = thickness direction (perpendicular
    to rib plane).

    Returns (x, y, z) arrays.
    """
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    x = u * cos_t + w * (-sin_t)
    y = u * sin_t + w * cos_t
    z = v
    return x, y, z


def compute_central_radius(n_ribs: int, thickness: float) -> float:
    """Compute the minimum radius where rib tabs / plate slots begin.

    Prevents overlap of adjacent slots near the central axis.
    """
    r = n_ribs * thickness / (2 * np.pi) * 1.5
    return max(r, thickness * 2)
