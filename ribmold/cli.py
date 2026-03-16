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
                        help="Export assembled mold as a 3D STL file (e.g. --export-3d mold.stl)")
    parser.add_argument("--hinge", action="store_true",
                        help="Split base plate and top ring into two halves with hinge/latch holes")
    return parser.parse_args(argv)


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
    base = make_base_plate(
        n_ribs=n_ribs,
        outer_radius=base_outer_radius,
        thickness=args.t,
    )

    split_angle_deg = 360.0 / n_ribs / 2  # midway between rib 0 and rib 1

    if args.hinge:
        from shapely.affinity import translate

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
        padding = 10.0
        laid_out = []

        # Tile ribs in columns, then place plate/ring pieces in a row below
        rib_bounds = rib_poly.bounds
        rib_w = rib_bounds[2] - rib_bounds[0]
        rib_h = rib_bounds[3] - rib_bounds[1]
        ribs_per_col = 2
        cursor_x = 0.0
        for i in range(n_ribs):
            col = i // ribs_per_col
            row = i % ribs_per_col
            x = col * (rib_w + padding)
            y = row * (rib_h + padding)
            shifted = translate(rib_poly,
                                xoff=x - rib_bounds[0],
                                yoff=y - rib_bounds[1])
            laid_out.append((shifted, f"Rib {i+1}"))
        # Track where ribs end
        n_cols = (n_ribs + ribs_per_col - 1) // ribs_per_col
        cursor_x = n_cols * (rib_w + padding)

        # Place plate/ring pieces in a row after the ribs
        plate_pieces = [p for p in hinge_pieces if not p[1].startswith("Rib")]
        for poly, label in plate_pieces:
            bx0, by0, bx1, by1 = poly.bounds
            shifted = translate(poly, xoff=cursor_x - bx0, yoff=-by0)
            laid_out.append((shifted, label))
            cursor_x += (bx1 - bx0) + padding

        layout_path = out_dir / "all_pieces.dxf"
        multi_polygon_to_dxf(laid_out, layout_path)
        print(f"  Wrote {layout_path} (all pieces laid out)")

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
