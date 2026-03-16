"""3D assembled preview built directly from the output DXF files."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .dxf_export import load_polylines_from_dxf
from .geometry_utils import rib_local_to_world


def rib_2d_to_3d_faces(
    polyline_2d: np.ndarray,
    theta: float,
    thickness: float,
) -> list[np.ndarray]:
    """Convert a 2D rib polyline to 3D faces for the assembled mold.

    The rib's 2D coordinates are (u, v) where u = radial distance, v = height.
    In 3D, the rib plane passes through the Z-axis at angle theta.
    We create front and back faces offset by ±thickness/2 perpendicular to the plane.

    Returns a list of Nx3 arrays representing quad faces for matplotlib.
    """
    half_t = thickness / 2.0
    n = len(polyline_2d)
    faces = []

    def to_3d(u, v, offset):
        x, y, z = rib_local_to_world(
            np.float64(u), np.float64(v), np.float64(offset), theta
        )
        return np.array([float(x), float(y), float(z)])

    # Front face (single polygon)
    front = np.array([to_3d(u, v, half_t) for u, v in polyline_2d])
    faces.append(front)

    # Back face
    back = np.array([to_3d(u, v, -half_t) for u, v in polyline_2d])
    faces.append(back)

    # Side quads connecting front to back along the polyline edge
    for i in range(n - 1):
        u0, v0 = polyline_2d[i]
        u1, v1 = polyline_2d[i + 1]
        quad = np.array([
            to_3d(u0, v0, half_t),
            to_3d(u1, v1, half_t),
            to_3d(u1, v1, -half_t),
            to_3d(u0, v0, -half_t),
        ])
        faces.append(quad)

    return faces


def plate_2d_to_3d_faces(
    polylines: list[np.ndarray],
    z_height: float,
    thickness: float,
) -> list[np.ndarray]:
    """Convert horizontal plate polylines (base plate / top ring) to 3D faces.

    The plate sits in the XY plane at z_height. We only render the top and
    bottom flat faces.
    """
    faces = []
    half_t = thickness / 2.0

    for poly_2d in polylines:
        # Top face
        top = np.column_stack([poly_2d[:, 0], poly_2d[:, 1],
                               np.full(len(poly_2d), z_height + half_t)])
        faces.append(top)

        # Bottom face
        bot = np.column_stack([poly_2d[:, 0], poly_2d[:, 1],
                               np.full(len(poly_2d), z_height - half_t)])
        faces.append(bot)

    return faces


def preview_assembled(
    output_dir: str | Path,
    n_ribs: int,
    thickness: float,
    save_path: str | Path | None = None,
    tab_depth: float = 15.0,
    top_margin: float = 2.0,
    hinge: bool = False,
) -> None:
    """Build and display a 3D preview of the assembled mold from DXF files.

    Parameters
    ----------
    output_dir : path
        Directory containing rib.dxf, base_plate.dxf, and optionally top_ring.dxf.
    n_ribs : int
        Number of radius ribs.
    thickness : float
        Plywood thickness in mm.
    save_path : path, optional
        If given, save the figure to this path instead of showing interactively.
    hinge : bool
        If True, load _A/_B split files with two-tone coloring.
    """
    output_dir = Path(output_dir)
    all_faces = []
    all_colors = []

    # --- Load single rib template and place at each angle ---
    rib_path = output_dir / "rib.dxf"
    rib_polylines = []
    if rib_path.exists():
        rib_polylines = load_polylines_from_dxf(rib_path)
        for i in range(n_ribs):
            theta = i * 2 * np.pi / n_ribs
            for poly_2d in rib_polylines:
                faces = rib_2d_to_3d_faces(poly_2d, theta, thickness)
                all_faces.extend(faces)
                all_colors.extend(["#d4a574"] * len(faces))  # plywood tan

    z_base = 0.0
    z_top = 0.0
    if rib_polylines:
        z_base = min(p[:, 1].min() for p in rib_polylines)
        z_top = max(p[:, 1].max() for p in rib_polylines) - top_margin

    # --- Load and position base plate ---
    # In hinge mode, half B sits one thickness below half A so ears stack
    if hinge:
        _HALF_COLORS = {"_A": "#8B6914", "_B": "#6B8E23"}  # dark wood / olive
        base_z = {"_A": z_base, "_B": z_base - thickness}
        for suffix, color in _HALF_COLORS.items():
            bp = output_dir / f"base_plate{suffix}.dxf"
            if bp.exists():
                polylines = load_polylines_from_dxf(bp)
                faces = plate_2d_to_3d_faces(polylines, z_height=base_z[suffix], thickness=thickness)
                all_faces.extend(faces)
                all_colors.extend([color] * len(faces))
        # Shim on top of half B, flush with half A
        shim_path = output_dir / "base_plate_B_shim.dxf"
        if shim_path.exists():
            polylines = load_polylines_from_dxf(shim_path)
            faces = plate_2d_to_3d_faces(polylines, z_height=z_base, thickness=thickness)
            all_faces.extend(faces)
            all_colors.extend(["#9ACD32"] * len(faces))  # yellow-green to distinguish
    else:
        base_path = output_dir / "base_plate.dxf"
        if base_path.exists():
            polylines = load_polylines_from_dxf(base_path)
            faces = plate_2d_to_3d_faces(polylines, z_height=z_base, thickness=thickness)
            all_faces.extend(faces)
            all_colors.extend(["#8B6914"] * len(faces))

    # --- Load and position top ring ---
    # In hinge mode, half B sits one thickness above half A
    if hinge:
        ring_z = {"_A": z_top, "_B": z_top + thickness}
        for suffix, color in _HALF_COLORS.items():
            rp = output_dir / f"top_ring{suffix}.dxf"
            if rp.exists():
                polylines = load_polylines_from_dxf(rp)
                faces = plate_2d_to_3d_faces(polylines, z_height=ring_z[suffix], thickness=thickness)
                all_faces.extend(faces)
                all_colors.extend([color] * len(faces))
    else:
        ring_path = output_dir / "top_ring.dxf"
        if ring_path.exists():
            polylines = load_polylines_from_dxf(ring_path)
            faces = plate_2d_to_3d_faces(polylines, z_height=z_top, thickness=thickness)
            all_faces.extend(faces)
            all_colors.extend(["#8B6914"] * len(faces))

    # --- Render ---
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection="3d")

    collection = Poly3DCollection(
        all_faces,
        facecolors=all_colors,
        edgecolors="#5a3a1a",
        linewidths=0.3,
        alpha=0.85,
    )
    ax.add_collection3d(collection)

    # Auto-scale axes
    all_pts = np.vstack(all_faces)
    x_min, y_min, z_min = all_pts.min(axis=0)
    x_max, y_max, z_max = all_pts.max(axis=0)
    pad = 10

    # Equal aspect ratio
    max_range = max(x_max - x_min, y_max - y_min, z_max - z_min) / 2 + pad
    mid_x = (x_max + x_min) / 2
    mid_y = (y_max + y_min) / 2
    mid_z = (z_max + z_min) / 2
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("Z (mm)")
    ax.set_title(f"Assembled Rib Mold — {n_ribs} ribs, {thickness}mm plywood")

    # Nice viewing angle
    ax.view_init(elev=25, azim=135)

    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        print(f"Preview saved to {save_path}")
    else:
        plt.show()
