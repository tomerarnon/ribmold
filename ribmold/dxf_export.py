"""DXF I/O — read and write Shapely polygons via ezdxf."""

from pathlib import Path

import ezdxf
import numpy as np
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def polygon_to_dxf(
    polygon: Polygon,
    filepath: str | Path,
    label: str = "",
) -> None:
    """Write a Shapely polygon (with holes) to a DXF file.

    Parameters
    ----------
    polygon : Polygon
        The polygon to export. Holes become interior cut lines.
    filepath : str or Path
        Output DXF file path.
    label : str
        Optional label text placed near the polygon centroid.
    """
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # Create layers
    doc.layers.add("CUT", color=7)    # white
    doc.layers.add("LABEL", color=3)  # green

    _add_polygon_to_msp(msp, polygon)

    # Add label text
    if label:
        centroid = polygon.centroid
        msp.add_text(
            label,
            dxfattribs={
                "layer": "LABEL",
                "height": 5.0,
                "insert": (centroid.x, centroid.y),
            },
        )

    doc.saveas(str(filepath))


def multi_polygon_to_dxf(
    polygons: list[tuple[Polygon, str]],
    filepath: str | Path,
) -> None:
    """Write multiple labeled polygons into a single DXF file.

    Parameters
    ----------
    polygons : list of (Polygon, label) tuples
    filepath : str or Path
    """
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    doc.layers.add("CUT", color=7)
    doc.layers.add("LABEL", color=3)

    for poly, label in polygons:
        _add_polygon_to_msp(msp, poly)
        if label:
            centroid = poly.centroid
            msp.add_text(
                label,
                dxfattribs={
                    "layer": "LABEL",
                    "height": 5.0,
                    "insert": (centroid.x, centroid.y),
                },
            )

    doc.saveas(str(filepath))


def _add_polygon_to_msp(msp, polygon: Polygon | MultiPolygon | GeometryCollection) -> None:
    """Add polygon ring(s) as LWPOLYLINE entities on the CUT layer."""
    if isinstance(polygon, (MultiPolygon, GeometryCollection)):
        for geom in polygon.geoms:
            if isinstance(geom, (Polygon, MultiPolygon, GeometryCollection)):
                _add_polygon_to_msp(msp, geom)
        return

    # Exterior ring
    _add_ring(msp, polygon.exterior)

    # Interior rings (holes)
    for interior in polygon.interiors:
        _add_ring(msp, interior)


def _add_ring(msp, ring) -> None:
    """Add a single ring (LinearRing) as a closed LWPOLYLINE."""
    coords = list(ring.coords)
    if len(coords) < 2:
        return
    msp.add_lwpolyline(
        coords,
        dxfattribs={"layer": "CUT"},
        close=True,
    )


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def load_polylines_from_dxf(filepath: str | Path) -> list[np.ndarray]:
    """Read all LWPOLYLINE entities from a DXF file on the CUT layer.

    Returns a list of Nx2 arrays (closed polyline coordinates).
    """
    doc = ezdxf.readfile(str(filepath))
    msp = doc.modelspace()
    polylines = []
    for entity in msp:
        if entity.dxftype() == "LWPOLYLINE" and entity.dxf.layer == "CUT":
            pts = np.array([(p[0], p[1]) for p in entity.get_points()])
            if len(pts) >= 3:
                # Close the polyline if not already closed
                if not np.allclose(pts[0], pts[-1]):
                    pts = np.vstack([pts, pts[0]])
                polylines.append(pts)
    return polylines


def load_polygons_from_dxf(filepath: str | Path) -> list[Polygon]:
    """Read CUT-layer polylines from a DXF and reconstruct Shapely polygons.

    Uses spatial containment to correctly reconstruct exterior/hole
    relationships, handling round-tripped MultiPolygons.
    Tiny fragments (area < 5 mm²) are discarded.

    Always returns a list of polygons (even if only one).
    """
    doc = ezdxf.readfile(str(filepath))
    msp = doc.modelspace()
    rings = []
    for entity in msp:
        if entity.dxftype() == "LWPOLYLINE" and entity.dxf.layer == "CUT":
            pts = [(p[0], p[1]) for p in entity.get_points()]
            if len(pts) >= 3:
                rings.append(pts)

    if not rings:
        raise ValueError(f"No CUT polylines found in {filepath}")

    # Build simple polygons from each ring and compute areas
    ring_polys = [Polygon(r) for r in rings]
    areas = [abs(p.area) for p in ring_polys]

    # Discard tiny fragments (< 5 mm²)
    valid = [(rings[i], ring_polys[i], areas[i])
             for i in range(len(rings)) if areas[i] >= 5.0]
    if not valid:
        raise ValueError(f"No significant polygons found in {filepath}")

    # Sort by area descending — largest rings are outermost
    valid.sort(key=lambda x: x[2], reverse=True)

    # Use containment to determine nesting depth of each ring.
    # Even depth (0, 2, 4...) = exterior, odd depth (1, 3...) = hole.
    ring_data = []  # (coords, poly, area, depth)
    for ring_coords, ring_poly, area in valid:
        depth = 0
        for _, other_poly, _, _ in ring_data:
            if other_poly.contains(ring_poly.representative_point()):
                depth += 1
        ring_data.append((ring_coords, ring_poly, area, depth))

    # Group: even-depth rings are exteriors; odd-depth rings are holes of
    # the smallest containing even-depth ring.
    exteriors = []  # list of (coords, poly, [hole_coords, ...])
    for coords, poly, area, depth in ring_data:
        if depth % 2 == 0:
            exteriors.append((coords, poly, []))
        else:
            # Find the smallest exterior that contains this hole
            best = None
            for ext_coords, ext_poly, holes in exteriors:
                if ext_poly.contains(poly.representative_point()):
                    if best is None or ext_poly.area < best[1].area:
                        best = (ext_coords, ext_poly, holes)
            if best:
                best[2].append(coords)

    # Build polygons
    polygons = []
    for ext_coords, _ext_poly, holes in exteriors:
        poly = Polygon(ext_coords, holes)
        if poly.is_valid and poly.area >= 5.0:
            polygons.append(poly)

    if not polygons:
        raise ValueError(f"Could not reconstruct valid polygon(s) from {filepath}")

    return polygons
