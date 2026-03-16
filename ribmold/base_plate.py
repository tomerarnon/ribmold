"""Base plate and top ring generation.

Structural principle: blown glass pushes ribs outward, so horizontal rings
must act as barrel hoops — solid outer rim with slots opening from the
inside.  Ribs slide in from the center; the continuous outer rim prevents
them from splaying outward.

Uses radius ribs: n_ribs single-arm slots spaced at 360°/n_ribs.
"""

import numpy as np
from shapely.geometry import MultiPolygon, Polygon
from shapely.affinity import rotate
from shapely.ops import unary_union
from shapely import box as shapely_box

from .geometry_utils import compute_central_radius

# Fraction of plate/ring radial width to keep as solid outer rim
RIM_FRACTION = 0.2


def make_base_plate(
    n_ribs: int,
    outer_radius: float,
    thickness: float,
) -> Polygon:
    """Generate a circular base plate with radial slots for radius ribs.

    Parameters
    ----------
    n_ribs : int
        Number of radius ribs (slots).
    outer_radius : float
        Radius of the base plate circle (mm).
    thickness : float
        Plywood thickness = slot width (mm).
    """
    circle = _make_circle(outer_radius, n_points=256)

    # Slot start radius — slots don't go all the way to center to avoid overlap
    central_radius = compute_central_radius(n_ribs, thickness)

    plate = circle  # solid disk, no central hole

    # Slots are enclosed rectangles from central_radius outward, leaving solid outer rim
    rim_width = (outer_radius - central_radius) * RIM_FRACTION
    slot_depth = outer_radius - central_radius - rim_width

    for i in range(n_ribs):
        theta_deg = i * 360.0 / n_ribs
        slot = _make_radial_slot(central_radius, slot_depth, thickness)
        slot_rotated = rotate(slot, theta_deg, origin=(0, 0))
        plate = plate.difference(slot_rotated)

    return plate


def make_top_ring(
    n_ribs: int,
    inner_radius: float,
    ring_width: float,
    thickness: float,
    slot_depth: float | None = None,
) -> Polygon:
    """Generate an annular top ring with radial slots for radius ribs.

    The ring's inner edge is inside the ribs so the solid portions between
    slots grip the rib surfaces.  Slots open from the inner edge; everything
    beyond the slot tips is solid rim.

    Parameters
    ----------
    n_ribs : int
        Number of radius ribs (slots).
    inner_radius : float
        Inner radius of the ring (mm).
    ring_width : float
        Total width of the ring (mm).
    thickness : float
        Plywood thickness = slot width (mm).
    slot_depth : float, optional
        Radial depth of each slot from inner edge (mm).  If None, computed
        automatically as ring_width * (1 - RIM_FRACTION).
    """
    outer_radius = inner_radius + ring_width
    outer_circle = _make_circle(outer_radius, n_points=256)
    inner_circle = _make_circle(inner_radius, n_points=128)
    ring = outer_circle.difference(inner_circle)

    # Slots open from inner edge, everything beyond is solid rim
    if slot_depth is None:
        rim_width = ring_width * RIM_FRACTION
        slot_depth = ring_width - rim_width

    for i in range(n_ribs):
        theta_deg = i * 360.0 / n_ribs
        slot = _make_radial_slot(inner_radius, slot_depth, thickness)
        slot_rotated = rotate(slot, theta_deg, origin=(0, 0))
        ring = ring.difference(slot_rotated)

    return ring


def _make_circle(radius: float, n_points: int = 256) -> Polygon:
    """Create a circular Shapely polygon centered at origin."""
    angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    coords = np.column_stack([np.cos(angles) * radius, np.sin(angles) * radius])
    return Polygon(coords)


def _make_radial_slot(
    inner_radius: float,
    slot_depth: float,
    thickness: float,
) -> Polygon:
    """Create a single-arm radial slot along the +X axis.

    One rectangular arm starting at inner_radius and extending outward
    by slot_depth.
    """
    half_t = thickness / 2.0
    outer_stop = inner_radius + slot_depth

    return shapely_box(inner_radius, -half_t, outer_stop, half_t)
