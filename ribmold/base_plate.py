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
    slot_depth: float | None = None,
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
    slot_depth : float, optional
        Radial depth of each slot from the central hub (mm).  If None,
        computed automatically as the radial span minus a rim fraction.
        Pass ``rib_outer_extent - central_radius`` to align the slot
        ends with the actual rib edges.
    """
    circle = _make_circle(outer_radius, n_points=256)

    # Slot start radius — slots don't go all the way to center to avoid overlap
    central_radius = compute_central_radius(n_ribs, thickness)

    plate = circle  # solid disk, no central hole

    # Slots are enclosed rectangles from central_radius outward
    if slot_depth is None:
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


# ---------------------------------------------------------------------------
# Hinge split helpers
# ---------------------------------------------------------------------------

def _make_half_plane(split_angle_deg: float, outer_radius: float, side: str) -> Polygon:
    """Create a half-plane box for clipping, rotated to split_angle_deg.

    side='A' returns the half on the left of the split line (angular range
    split_angle .. split_angle+180), side='B' returns the other half.
    """
    # Start with a large box covering one half of the XY plane.
    # Box in +Y half: x in [-R, R], y in [0, R]
    R = outer_radius * 1.5
    half = shapely_box(-R, 0, R, R)
    # For side B, use the -Y half
    if side == "B":
        half = shapely_box(-R, -R, R, 0)
    return rotate(half, split_angle_deg, origin=(0, 0))


def split_plate_halves(
    plate: Polygon,
    split_angle_deg: float,
    outer_radius: float,
) -> tuple[Polygon, Polygon]:
    """Split a plate/ring along a diameter into two halves."""
    half_a = plate.intersection(_make_half_plane(split_angle_deg, outer_radius, "A"))
    half_b = plate.intersection(_make_half_plane(split_angle_deg, outer_radius, "B"))
    return half_a, half_b


def _make_ear(
    angle_deg: float,
    radial_dist: float,
    ear_width: float,
    ear_depth: float,
) -> Polygon:
    """Create a rectangular ear centered at (radial_dist, angle_deg).

    The rectangle is ear_width along the split-line (radial) direction and
    ear_depth perpendicular to it.  It straddles the split line so that when
    clipped to the plate outline and unioned with a half, it adds a tab
    extending into the other half's territory.
    """
    hw, hd = ear_width / 2, ear_depth / 2
    # Build axis-aligned at radial_dist along +X, then rotate into place
    rect = shapely_box(radial_dist - hw, -hd, radial_dist + hw, hd)
    return rotate(rect, angle_deg, origin=(0, 0))


def make_plate_halves(
    plate: Polygon,
    split_angle_deg: float,
    outer_radius: float,
    hole_dia: float = 6.0,
    hole_inset: float = 10.0,
) -> tuple[Polygon, Polygon]:
    """Split plate into two halves with overlapping ears for dowel hinge/latch.

    Each half is a semicircle plus small ears that extend past the split line.
    Both halves have ears at the same XY positions — in assembly they sit at
    different Z heights so the ears stack.  A vertical dowel through each
    overlapping ear pair acts as hinge (one side) or latch (other side).

    Ears are clipped to the original plate outline so they don't protrude
    beyond the disk/ring boundary.  Candidate positions that fall outside the
    plate (e.g. inside a ring's central hole) are skipped.
    """
    import math

    half_a, half_b = split_plate_halves(plate, split_angle_deg, outer_radius)

    # Ear sizing — enough material around the dowel hole
    ear_width = hole_dia * 2.5   # along split-line (radial) direction
    ear_depth = hole_dia * 2.5   # perpendicular to split line
    min_ear_area = ear_width * ear_depth * 0.25  # skip if clipped too small

    # Single dowel per side, near the outer rim
    r_candidates = [outer_radius - hole_inset]

    for edge_angle in (split_angle_deg, split_angle_deg + 180.0):
        for r in r_candidates:
            ear = _make_ear(edge_angle, r, ear_width, ear_depth)
            ear_clipped = ear.intersection(plate)
            if ear_clipped.is_empty or ear_clipped.area < min_ear_area:
                continue

            # Add the ear to both halves (they'll overlap at different Z)
            half_a = half_a.union(ear_clipped)
            half_b = half_b.union(ear_clipped)

            # Punch dowel hole at the ear center
            rad = math.radians(edge_angle)
            cx = r * math.cos(rad)
            cy = r * math.sin(rad)
            hole = _make_circle(hole_dia / 2, n_points=64)
            hole = Polygon([(x + cx, y + cy) for x, y in hole.exterior.coords])
            half_a = half_a.difference(hole)
            half_b = half_b.difference(hole)

    return half_a, half_b


def make_base_shim(
    plate: Polygon,
    split_angle_deg: float,
    outer_radius: float,
    hole_dia: float = 6.0,
    hole_inset: float = 10.0,
) -> Polygon:
    """Create a shim piece for the B-side base plate.

    The shim is a plain half-B semicircle (with rib slots) minus the ear
    footprints where half A's ears overlap.  No dowel holes — the ears
    already provide clearance for the dowels.
    """
    _, shim = split_plate_halves(plate, split_angle_deg, outer_radius)

    ear_width = hole_dia * 2.5
    ear_depth = hole_dia * 2.5
    min_ear_area = ear_width * ear_depth * 0.25

    r_candidates = [outer_radius - hole_inset]

    for edge_angle in (split_angle_deg, split_angle_deg + 180.0):
        for r in r_candidates:
            ear = _make_ear(edge_angle, r, ear_width, ear_depth)
            ear_clipped = ear.intersection(plate)
            if ear_clipped.is_empty or ear_clipped.area < min_ear_area:
                continue
            shim = shim.difference(ear_clipped)

    return shim
