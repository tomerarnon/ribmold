"""Export assembled mold as a 3D file, built from the output DXF files.

Supports OBJ (with named groups per piece) and STL (single merged mesh).
"""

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


def _write_vtp(mesh: trimesh.Trimesh, filepath: Path) -> None:
    """Write a trimesh as VTK PolyData XML (.vtp) — ASCII format."""
    verts = mesh.vertices
    faces = mesh.faces
    n_verts = len(verts)
    n_faces = len(faces)

    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">',
        '  <PolyData>',
        f'    <Piece NumberOfPoints="{n_verts}" NumberOfPolys="{n_faces}">',
        '      <Points>',
        '        <DataArray type="Float64" NumberOfComponents="3" format="ascii">',
    ]
    # Vertex coordinates
    coord_strs = []
    for v in verts:
        coord_strs.append(f"          {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    lines.extend(coord_strs)
    lines.extend([
        '        </DataArray>',
        '      </Points>',
        '      <Polys>',
        '        <DataArray type="Int32" Name="connectivity" format="ascii">',
    ])
    # Face connectivity
    conn_strs = []
    for f in faces:
        conn_strs.append(f"          {f[0]} {f[1]} {f[2]}")
    lines.extend(conn_strs)
    lines.extend([
        '        </DataArray>',
        '        <DataArray type="Int32" Name="offsets" format="ascii">',
    ])
    # Offsets (cumulative vertex count per face — always 3, 6, 9, ...)
    offsets = " ".join(str((i + 1) * 3) for i in range(n_faces))
    lines.append(f"          {offsets}")
    lines.extend([
        '        </DataArray>',
        '      </Polys>',
        '    </Piece>',
        '  </PolyData>',
        '</VTKFile>',
    ])
    filepath.write_text("\n".join(lines) + "\n")


def _merge_meshes(meshes: list[trimesh.Trimesh]) -> trimesh.Trimesh:
    """Concatenate multiple meshes into one and fix normals."""
    combined = trimesh.util.concatenate(meshes)
    combined.fix_normals()
    return combined


def export_assembled_stl(
    output_dir: str | Path,
    n_ribs: int,
    thickness: float,
    stl_path: str | Path,
    tab_depth: float = 15.0,
    top_margin: float = 2.0,
    hinge: bool = False,
) -> None:
    """Build and export the assembled mold as a 3D file.

    If the output path ends in .obj, exports with named groups so each piece
    (rib, plate half, ring half, shim) can be shown/hidden independently in
    viewers like ParaView or Blender.  Otherwise falls back to a single
    merged STL.
    """
    output_dir = Path(output_dir)
    out_path = Path(stl_path)

    # Collect named mesh groups: list of (name, [meshes])
    named_parts: list[tuple[str, list[trimesh.Trimesh]]] = []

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
            rib_meshes = []
            for poly in rib_polys:
                mesh = extrude_and_transform_rib(poly, theta, thickness)
                rib_meshes.append(mesh)
            total_faces = sum(len(m.faces) for m in rib_meshes)
            print(f"  Rib {i}: {total_faces} faces ({len(rib_polys)} piece(s))")
            named_parts.append((f"Rib_{i}", rib_meshes))

    # Base plate
    if hinge:
        z_offsets = {"_A": z_base, "_B": z_base - thickness}
        for suffix, z in z_offsets.items():
            bp = output_dir / f"base_plate{suffix}.dxf"
            if bp.exists():
                polys = load_polygons_from_dxf(bp)
                meshes = _extrude_polygons(polys, z, thickness)
                total_faces = sum(len(m.faces) for m in meshes)
                print(f"  Base_Plate{suffix}: {total_faces} faces at z={z:.1f}")
                named_parts.append((f"Base_Plate{suffix}", meshes))
        # Shim
        shim_path = output_dir / "base_plate_B_shim.dxf"
        if shim_path.exists():
            polys = load_polygons_from_dxf(shim_path)
            meshes = _extrude_polygons(polys, z_base, thickness)
            total_faces = sum(len(m.faces) for m in meshes)
            print(f"  Base_Plate_B_Shim: {total_faces} faces at z={z_base:.1f}")
            named_parts.append(("Base_Plate_B_Shim", meshes))
    else:
        base_path = output_dir / "base_plate.dxf"
        if base_path.exists():
            polys = load_polygons_from_dxf(base_path)
            meshes = _extrude_polygons(polys, z_base, thickness)
            total_faces = sum(len(m.faces) for m in meshes)
            print(f"  Base_Plate: {total_faces} faces")
            named_parts.append(("Base_Plate", meshes))

    # Top ring
    if hinge:
        z_offsets = {"_A": z_top, "_B": z_top + thickness}
        for suffix, z in z_offsets.items():
            rp = output_dir / f"top_ring{suffix}.dxf"
            if rp.exists():
                polys = load_polygons_from_dxf(rp)
                meshes = _extrude_polygons(polys, z, thickness)
                total_faces = sum(len(m.faces) for m in meshes)
                print(f"  Top_Ring{suffix}: {total_faces} faces at z={z:.1f}")
                named_parts.append((f"Top_Ring{suffix}", meshes))
    else:
        ring_path = output_dir / "top_ring.dxf"
        if ring_path.exists():
            polys = load_polygons_from_dxf(ring_path)
            meshes = _extrude_polygons(polys, z_top, thickness)
            total_faces = sum(len(m.faces) for m in meshes)
            print(f"  Top_Ring: {total_faces} faces")
            named_parts.append(("Top_Ring", meshes))

    if not named_parts:
        print("Error: no meshes to export")
        return

    # Export based on file extension
    ext = out_path.suffix.lower()

    if ext == ".vtm":
        # VTK Multi-Block: individual .vtp (VTK PolyData XML) per piece + XML index.
        # ParaView shows each as a separate block with its own visibility/color.
        import struct

        parts_dir = out_path.parent / (out_path.stem + "_parts")
        parts_dir.mkdir(parents=True, exist_ok=True)

        xml_lines = [
            '<?xml version="1.0"?>',
            '<VTKFile type="vtkMultiBlockDataSet" version="1.0">',
            '  <vtkMultiBlockDataSet>',
        ]
        for i, (name, meshes) in enumerate(named_parts):
            merged = _merge_meshes(meshes)
            part_file = f"{name}.vtp"
            _write_vtp(merged, parts_dir / part_file)
            rel_path = f"{parts_dir.name}/{part_file}"
            xml_lines.append(
                f'    <DataSet index="{i}" name="{name}" file="{rel_path}"/>'
            )

        xml_lines.extend([
            '  </vtkMultiBlockDataSet>',
            '</VTKFile>',
        ])
        out_path.write_text("\n".join(xml_lines) + "\n")

        total_faces = sum(
            sum(len(m.faces) for m in meshes) for _, meshes in named_parts
        )
        print(f"Assembled 3D mold exported to {out_path}")
        print(f"  {len(named_parts)} separate pieces in {parts_dir.name}/")
        print(f"  {total_faces} total faces")

    elif ext == ".obj":
        scene = trimesh.Scene()
        for name, meshes in named_parts:
            merged = _merge_meshes(meshes)
            scene.add_geometry(merged, geom_name=name)

        with open(out_path, 'w') as f:
            f.write(trimesh.exchange.obj.export_obj(scene))

        total_verts = sum(len(_merge_meshes(m).vertices) for _, m in named_parts)
        total_faces = sum(len(_merge_meshes(m).faces) for _, m in named_parts)
        print(f"Assembled 3D mold exported to {out_path}")
        print(f"  {len(named_parts)} named groups, {total_verts} vertices, {total_faces} faces")

    else:
        # STL or anything else: single merged mesh
        all_meshes = []
        for _, meshes in named_parts:
            all_meshes.extend(meshes)
        combined = _merge_meshes(all_meshes)
        combined.export(str(out_path))
        print(f"Assembled 3D mold exported to {out_path}")
        print(f"  {len(combined.vertices)} vertices, {len(combined.faces)} faces")
