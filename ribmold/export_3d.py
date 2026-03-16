"""Export assembled mold as a 3D STL, built from the output DXF files."""

from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import Polygon

from .dxf_export import load_polygons_from_dxf
from .geometry_utils import rib_local_to_world


def extrude_and_transform_rib(polygon: Polygon, theta: float, thickness: float) -> trimesh.Trimesh:
    """Extrude a 2D rib polygon and position it at angle theta in 3D.

    The polygon's coordinates are (u=radial, v=height). We extrude along a
    local axis perpendicular to the rib plane, then rotate into world space.
    """
    mesh = trimesh.creation.extrude_polygon(polygon, height=thickness)

    # Center the extrusion: shift from [0, thickness] to [-t/2, +t/2]
    mesh.vertices[:, 2] -= thickness / 2.0

    # Remap (u, v, w) to world (x, y, z)
    u = mesh.vertices[:, 0].copy()
    v = mesh.vertices[:, 1].copy()
    w = mesh.vertices[:, 2].copy()

    x, y, z = rib_local_to_world(u, v, w, theta)
    mesh.vertices[:, 0] = x
    mesh.vertices[:, 1] = y
    mesh.vertices[:, 2] = z

    return mesh


def extrude_and_position_plate(polygon: Polygon, z_height: float, thickness: float) -> trimesh.Trimesh:
    """Extrude a horizontal plate polygon and position at z_height."""
    mesh = trimesh.creation.extrude_polygon(polygon, height=thickness)
    # Center at z_height
    mesh.vertices[:, 2] += z_height - thickness / 2.0
    return mesh


def _extrude_polygons(polygons: list[Polygon], z_height: float, thickness: float) -> list[trimesh.Trimesh]:
    """Extrude a list of polygons as horizontal plates at z_height."""
    return [extrude_and_position_plate(p, z_height, thickness) for p in polygons]


def export_assembled_stl(
    output_dir: str | Path,
    n_ribs: int,
    thickness: float,
    stl_path: str | Path,
    tab_depth: float = 15.0,
    top_margin: float = 2.0,
) -> None:
    """Build and export the assembled mold as a single STL file."""
    output_dir = Path(output_dir)
    all_meshes = []

    # Load single rib template
    rib_path = output_dir / "rib.dxf"
    z_base, z_top = 0.0, 0.0
    if rib_path.exists():
        rib_polys = load_polygons_from_dxf(rib_path)
        z_base = min(p.bounds[1] for p in rib_polys)
        z_top = max(p.bounds[3] for p in rib_polys) - top_margin

        # Place radius rib at each angle (360°/n spacing)
        for i in range(n_ribs):
            theta = i * 2 * np.pi / n_ribs
            rib_faces = 0
            for poly in rib_polys:
                mesh = extrude_and_transform_rib(poly, theta, thickness)
                all_meshes.append(mesh)
                rib_faces += len(mesh.faces)
            print(f"  Rib {i}: {rib_faces} faces ({len(rib_polys)} piece(s))")

    # Base plate
    base_path = output_dir / "base_plate.dxf"
    if base_path.exists():
        polys = load_polygons_from_dxf(base_path)
        meshes = _extrude_polygons(polys, z_base, thickness)
        all_meshes.extend(meshes)
        total_faces = sum(len(m.faces) for m in meshes)
        print(f"  Base plate: {total_faces} faces ({len(meshes)} piece(s))")

    # Top ring
    ring_path = output_dir / "top_ring.dxf"
    if ring_path.exists():
        polys = load_polygons_from_dxf(ring_path)
        meshes = _extrude_polygons(polys, z_top, thickness)
        all_meshes.extend(meshes)
        total_faces = sum(len(m.faces) for m in meshes)
        print(f"  Top ring: {total_faces} faces ({len(meshes)} piece(s))")

    if not all_meshes:
        print("Error: no meshes to export")
        return

    combined = trimesh.util.concatenate(all_meshes)
    combined.fix_normals()

    out_path = Path(stl_path)
    combined.export(str(out_path))
    print(f"Assembled 3D mold exported to {out_path}")
    print(f"  {len(combined.vertices)} vertices, {len(combined.faces)} faces")
