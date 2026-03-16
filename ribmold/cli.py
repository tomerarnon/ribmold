"""CLI entry point for the ribmold generator."""

import argparse
import sys
from pathlib import Path

import numpy as np

from .slicer import load_stl, slice_radial
from .rib_profile import path3d_to_2d_polygon, build_radius_rib
from .base_plate import make_base_plate, make_top_ring, make_plate_halves, make_base_shim
from .dxf_export import polygon_to_dxf, multi_polygon_to_dxf
from .geometry_utils import compute_central_radius


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="ribmold",
        description="Generate laser-cuttable DXF rib mold pieces from an STL file.",
    )
    parser.add_argument("input", type=str, help="Path to input STL file")
    parser.add_argument("-n", type=int, default=14, help="Number of radius ribs (default: 14)")
    parser.add_argument("-t", type=float, default=6.0, help="Plywood thickness in mm (default: 6.0)")
    parser.add_argument("--margin", type=float, default=15.0, help="Extra material beyond glass profile on sides in mm (default: 15.0)")
    parser.add_argument("--top-margin", type=float, default=None, help="Extra material above glass rim in mm (default: same as --margin, use 0 for open top)")
    parser.add_argument("--tab-depth", type=float, default=15.0, help="Tab length into base plate in mm (default: 15.0)")
    parser.add_argument("--top-ring", action="store_true", help="Generate a top ring")
    parser.add_argument("--ring-width", type=float, default=15.0, help="Top ring overlap width in mm (default: 15.0)")
    parser.add_argument("-o", type=str, default="./output", help="Output directory for DXFs (default: ./output)")
    parser.add_argument("--preview", type=str, nargs="?", const="show",
                        help="Show 3D assembled preview. Optionally pass a file path to save as PNG instead.")
    parser.add_argument("--export-3d", type=str, default=None,
                        help="Export assembled 3D mold (.obj for named groups, .stl for single mesh)")
    parser.add_argument("--hinge", action="store_true",
                        help="Split base plate and top ring into two halves with hinge/latch holes")
    return parser.parse_args(argv)


def _pack_polygons(pieces, gap=3.0, rotations=(0, 90, 180, 270)):
    """Pack polygons tightly using bottom-left placement with polygon collision.

    For each piece, tries candidate positions derived from the edges of
    already-placed pieces plus a coarse grid, at each of the given rotation
    angles.  Picks the position/rotation that minimises the enclosing
    rectangle.  Uses actual Shapely polygon intersection instead of bounding
    boxes, so pieces nest into each other's concave regions.
    """
    from shapely.affinity import translate as sh_translate, rotate as sh_rotate

    # Normalise each piece so its bounding box starts at (0, 0)
    items = []
    for poly, label in pieces:
        b = poly.bounds
        items.append((sh_translate(poly, -b[0], -b[1]), label))

    # Place largest (by bbox area) first — they're hardest to fit later
    items.sort(key=lambda x: -(x[0].bounds[2] * x[0].bounds[3]))

    placed = []           # (polygon, label)
    placed_buffered = []  # collision geometry (each piece buffered by half_gap)
    half_gap = gap / 2.0

    for poly, label in items:
        # --- Build rotated variants of this piece ---
        variants = []
        for angle in rotations:
            if angle == 0:
                rotated = poly
            else:
                rotated = sh_rotate(poly, angle, origin='centroid')
            # Re-normalise to (0, 0) after rotation
            b = rotated.bounds
            rotated = sh_translate(rotated, -b[0], -b[1])
            variants.append(rotated)

        # --- Build candidate bottom-left positions ---
        cands = {(0.0, 0.0)}

        for pp, _ in placed:
            pb = pp.bounds
            # Right of / above each placed piece
            cands.add((pb[2] + gap, 0.0))
            cands.add((pb[2] + gap, pb[1]))
            cands.add((0.0, pb[3] + gap))
            cands.add((pb[0], pb[3] + gap))

        # Cross-product: right of piece i, above piece j
        pbounds = [pp.bounds for pp, _ in placed]
        for bi in pbounds:
            for bj in pbounds:
                cands.add((bi[2] + gap, bj[3] + gap))

        # Coarse grid within current envelope to catch concave nesting
        if placed:
            max_pw = max(v.bounds[2] for v in variants)
            max_ph = max(v.bounds[3] for v in variants)
            env_x = max(b[2] for b in pbounds) + gap + max_pw
            env_y = max(b[3] for b in pbounds) + gap + max_ph
            step = max(max_pw, max_ph) * 0.4
            gx = 0.0
            while gx < env_x:
                gy = 0.0
                while gy < env_y:
                    cands.add((round(gx, 1), round(gy, 1)))
                    gy += step
                gx += step

        # --- Evaluate candidates x variants ---
        best_pos = None
        best_variant = None
        best_score = (float('inf'), float('inf'))

        for variant in variants:
            pw, ph = variant.bounds[2], variant.bounds[3]

            for cx, cy in cands:
                if cx < -0.01 or cy < -0.01:
                    continue

                cand_poly = sh_translate(variant, cx, cy)
                cand_buf = cand_poly.buffer(half_gap)

                collision = False
                for pbuf in placed_buffered:
                    if cand_buf.intersects(pbuf):
                        collision = True
                        break

                if not collision:
                    # Score: max dimension (favours squarish layouts),
                    # tiebreak by area
                    all_right = max((pp.bounds[2] for pp, _ in placed), default=0)
                    all_top = max((pp.bounds[3] for pp, _ in placed), default=0)
                    enc_w = max(all_right, cx + pw)
                    enc_h = max(all_top, cy + ph)
                    score = (max(enc_w, enc_h), enc_w * enc_h)
                    if score < best_score:
                        best_score = score
                        best_pos = (cx, cy)
                        best_variant = variant

        if best_pos is None:
            # Fallback: far right
            max_x = max((pp.bounds[2] for pp, _ in placed), default=0) + gap
            best_pos = (max_x, 0.0)
            best_variant = variants[0]

        final = sh_translate(best_variant, best_pos[0], best_pos[1])
        placed.append((final, label))
        placed_buffered.append(final.buffer(half_gap))

    return placed


def main(argv=None):
    args = parse_args(argv)
    stl_path = Path(args.input)
    out_dir = Path(args.o)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_ribs = args.n
    if n_ribs % 2 != 0:
        print("Warning: odd number of radius ribs rounded down to even (need pairs for cutting planes)")
        n_ribs = n_ribs - 1

    effective_top_margin = args.top_margin if args.top_margin is not None else args.margin

    print(f"Loading STL: {stl_path}")
    mesh = load_stl(stl_path)
    bounds = mesh.bounds
    print(f"  Mesh bounds: {bounds[0]} → {bounds[1]}")

    n_planes = n_ribs // 2
    print(f"Slicing into {n_planes} radial planes ({n_ribs} radius ribs)...")
    sections = slice_radial(mesh, n_ribs)
    print(f"  Got {len(sections)} valid cross-sections")

    if not sections:
        print("Error: no valid cross-sections produced. Check that the STL is centered on the Z-axis.")
        sys.exit(1)

    # Tab inner radius — shared with base plate slot computation
    tab_inner_radius = compute_central_radius(n_ribs, args.t)

    # Build rib from first cross-section (all are functionally identical)
    theta0, section0 = sections[0]
    glass_poly = path3d_to_2d_polygon(section0, theta0)
    rib_poly = build_radius_rib(
        glass_poly, margin=args.margin, tab_depth=args.tab_depth,
        top_margin=args.top_margin, tab_inner_radius=tab_inner_radius,
    )

    # Track extents from the radius rib
    rb = rib_poly.bounds if not isinstance(rib_poly, list) else rib_poly[0].bounds
    max_radial_extent = rb[2]  # positive-u max

    # Export single rib DXF
    rib_dxf_path = out_dir / "rib.dxf"
    polygon_to_dxf(rib_poly, rib_dxf_path, label=f"Rib (x{n_ribs})")
    print(f"  Wrote {rib_dxf_path} (cut {n_ribs} copies)")

    # Base plate
    print("Generating base plate...")
    base_outer_radius = max_radial_extent + args.ring_width
    base_slot_depth = max_radial_extent - tab_inner_radius
    base = make_base_plate(
        n_ribs=n_ribs,
        outer_radius=base_outer_radius,
        thickness=args.t,
        slot_depth=base_slot_depth,
    )

    split_angle_deg = 360.0 / n_ribs / 2  # midway between rib 0 and rib 1

    if args.hinge:
        base_a, base_b = make_plate_halves(base, split_angle_deg, base_outer_radius)
        polygon_to_dxf(base_a, out_dir / "base_plate_A.dxf", label="Base Plate A (hinge)")
        polygon_to_dxf(base_b, out_dir / "base_plate_B.dxf", label="Base Plate B (latch)")
        # Shim: half B semicircle with cutouts for half A's ear footprints
        shim = make_base_shim(base, split_angle_deg, base_outer_radius)
        polygon_to_dxf(shim, out_dir / "base_plate_B_shim.dxf", label="Base Plate B Shim")
        print(f"  Wrote base_plate_A.dxf, base_plate_B.dxf, base_plate_B_shim.dxf")

        # Collect all hinge pieces for combined layout DXF
        hinge_pieces = [(rib_poly, f"Rib {i+1}") for i in range(n_ribs)]
        hinge_pieces.extend([
            (base_a, "Base Plate A"),
            (base_b, "Base Plate B"),
            (shim, "Base B Shim"),
        ])
    else:
        base_path = out_dir / "base_plate.dxf"
        polygon_to_dxf(base, base_path, label="Base Plate")
        print(f"  Wrote {base_path}")

    # Top ring
    if args.top_ring:
        print("Generating top ring...")
        ring_overlap = args.ring_width
        ring_inner = max_radial_extent - ring_overlap
        ring_total_width = 2 * args.ring_width
        ring_slot_depth = ring_overlap * (1 - 0.2)
        ring_outer_radius = ring_inner + ring_total_width
        ring = make_top_ring(
            n_ribs=n_ribs,
            inner_radius=ring_inner,
            ring_width=ring_total_width,
            thickness=args.t,
            slot_depth=ring_slot_depth,
        )

        if args.hinge:
            ring_a, ring_b = make_plate_halves(ring, split_angle_deg, ring_outer_radius)
            polygon_to_dxf(ring_a, out_dir / "top_ring_A.dxf", label="Top Ring A (hinge)")
            polygon_to_dxf(ring_b, out_dir / "top_ring_B.dxf", label="Top Ring B (latch)")
            print(f"  Wrote top_ring_A.dxf, top_ring_B.dxf")
            hinge_pieces.extend([
                (ring_a, "Top Ring A"),
                (ring_b, "Top Ring B"),
            ])
        else:
            ring_path = out_dir / "top_ring.dxf"
            polygon_to_dxf(ring, ring_path, label="Top Ring")
            print(f"  Wrote {ring_path}")

    # Combined layout DXF with all pieces arranged for laser cutting
    if args.hinge:
        laid_out = _pack_polygons(hinge_pieces, gap=3.0)
        layout_path = out_dir / "all_pieces.dxf"
        multi_polygon_to_dxf(laid_out, layout_path)
        # Report layout size
        from shapely.ops import unary_union
        all_bounds = unary_union([p for p, _ in laid_out]).bounds
        w = all_bounds[2] - all_bounds[0]
        h = all_bounds[3] - all_bounds[1]
        print(f"  Wrote {layout_path} ({w:.0f} x {h:.0f} mm)")

    print(f"\nDone! {n_ribs} radius rib(s) + base plate written to {out_dir}/")

    # Export assembled 3D STL
    if args.export_3d:
        from .export_3d import export_assembled_stl
        export_assembled_stl(
            out_dir, n_ribs=n_ribs, thickness=args.t, stl_path=args.export_3d,
            tab_depth=args.tab_depth, top_margin=effective_top_margin,
            hinge=args.hinge,
        )

    # Preview
    if args.preview is not None:
        from .preview import preview_assembled
        save_path = None if args.preview == "show" else args.preview
        preview_assembled(
            out_dir, n_ribs=n_ribs, thickness=args.t, save_path=save_path,
            tab_depth=args.tab_depth, top_margin=effective_top_margin,
            hinge=args.hinge,
        )


if __name__ == "__main__":
    main()
