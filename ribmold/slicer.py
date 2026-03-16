"""STL loading and radial plane intersection."""

from pathlib import Path

import numpy as np
import trimesh

from .geometry_utils import plane_normal_from_angle


def load_stl(path: str | Path) -> trimesh.Trimesh:
    """Load an STL file and return a Trimesh mesh."""
    mesh = trimesh.load(str(path), force="mesh")
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"Failed to load a single mesh from {path}")
    return mesh


def slice_radial(mesh: trimesh.Trimesh, n_ribs: int) -> list[tuple[float, trimesh.path.Path3D]]:
    """Slice the mesh with vertical planes through the Z-axis for radius ribs.

    n_ribs radius ribs need n_ribs/2 cutting planes (each plane gives two
    opposite radius ribs).  Returns a list of (angle, Path3D) pairs — one
    per cutting plane.
    """
    origin = np.array([0.0, 0.0, 0.0])
    results = []
    n_planes = n_ribs // 2

    for i in range(n_planes):
        theta = i * np.pi / n_planes
        normal = plane_normal_from_angle(theta)
        section = mesh.section(plane_origin=origin, plane_normal=normal)
        if section is None:
            print(f"  Warning: no cross-section at angle {np.degrees(theta):.1f}°, skipping")
            continue
        results.append((theta, section))

    return results
