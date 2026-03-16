"""Convert 3D cross-sections to 2D rib polygons."""

import numpy as np
from shapely.geometry import LinearRing, MultiPolygon, Polygon
from shapely.ops import unary_union
from shapely import box as shapely_box

from .geometry_utils import project_to_rib_frame


def path3d_to_2d_polygon(section, theta: float) -> Polygon:
    """Project a trimesh Path3D cross-section into a 2D Shapely polygon.

    Handles multiple discrete loops (entities) by projecting each into the rib
    frame, building individual polygons, and taking their union.
    """
    polygons = []

    # section.discrete gives list of (n,3) arrays, one per entity/loop
    discrete = section.discrete
    for vertices_3d in discrete:
        pts_2d = project_to_rib_frame(np.asarray(vertices_3d), theta)
        if len(pts_2d) < 3:
            continue
        ring = LinearRing(pts_2d)
        if ring.is_valid and ring.length > 0:
            polygons.append(Polygon(ring))

    if not polygons:
        raise ValueError(f"No valid polygons found for rib at angle {np.degrees(theta):.1f}°")

    merged = unary_union(polygons)
    if isinstance(merged, MultiPolygon):
        # Take the convex hull to ensure a single connected rib shape
        merged = merged.convex_hull
    if not isinstance(merged, Polygon):
        raise ValueError(f"Could not form a valid polygon for rib at angle {np.degrees(theta):.1f}°")
    return merged


def build_radius_rib(
    glass_polygon: Polygon,
    margin: float,
    tab_depth: float,
    top_margin: float | None = None,
    tab_inner_radius: float = 0.0,
) -> Polygon:
    """Build a radius rib (positive-u half) from the glass cross-section.

    The full-diameter glass cross-section is clipped to u >= 0, then
    subtracted from a bounding rectangle to form the rib profile.

    Parameters
    ----------
    glass_polygon : Polygon
        The 2D glass cross-section (full diameter, filled).
    margin : float
        Extra material beyond glass profile on the outer side (mm).
    tab_depth : float
        How far the rib extends below the glass bottom, forming the tab
        that slots into the base plate (mm).
    top_margin : float or None
        Extra material above the glass rim (mm). If None, uses margin.
        Set to 0 for an open top (blow pipe clearance).
    tab_inner_radius : float
        Inner start of the tab (mm). The tab doesn't extend to u=0,
        preventing overlap of all ribs at the central axis.
    """
    if top_margin is None:
        top_margin = margin

    bounds = glass_polygon.bounds  # (minx, miny, maxx, maxy)
    _u_min, v_min, u_max, v_max = bounds

    # Clip glass to positive-u half
    clip_box = shapely_box(0, v_min - tab_depth - 1, u_max + margin + 1, v_max + margin + 1)
    glass_half = glass_polygon.intersection(clip_box)

    # Main body: from u=0 to u_max+margin
    main_body = shapely_box(
        0,
        v_min,
        u_max + margin,
        v_max + top_margin,
    )

    # Tab: from tab_inner_radius to u_max+margin, below the glass
    if tab_depth > 0:
        tab = shapely_box(
            tab_inner_radius,
            v_min - tab_depth,
            u_max + margin,
            v_min,
        )
        outline = unary_union([main_body, tab])
    else:
        outline = main_body

    # Subtract the glass shape — the rib hugs the exterior surface
    rib = outline.difference(glass_half)

    if rib.is_empty:
        raise ValueError("Rib polygon is empty after subtracting glass shape")

    # If difference produces a MultiPolygon, keep all significant pieces
    if isinstance(rib, MultiPolygon):
        significant = [g for g in rib.geoms if g.area > 10.0]
        if len(significant) == 1:
            return significant[0]
        if not significant:
            raise ValueError("Rib polygon has no significant pieces after subtracting glass shape")
        return MultiPolygon(significant)

    return rib
