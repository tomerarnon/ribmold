"""CLI entry point for the ribmold generator."""

import argparse
import sys
from pathlib import Path

import numpy as np

from .slicer import load_stl, slice_radial
from .rib_profile import path3d_to_2d_polygon, build_radius_rib
from .base_plate import make_base_plate, make_top_ring
from .dxf_export import polygon_to_dxf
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
    base = make_base_plate(
        n_ribs=n_ribs,
        outer_radius=max_radial_extent + args.ring_width,
        thickness=args.t,
    )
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
        ring = make_top_ring(
            n_ribs=n_ribs,
            inner_radius=ring_inner,
            ring_width=ring_total_width,
            thickness=args.t,
            slot_depth=ring_slot_depth,
        )
        ring_path = out_dir / "top_ring.dxf"
        polygon_to_dxf(ring, ring_path, label="Top Ring")
        print(f"  Wrote {ring_path}")

    print(f"\nDone! {n_ribs} radius rib(s) + base plate written to {out_dir}/")

    # Export assembled 3D STL
    if args.export_3d:
        from .export_3d import export_assembled_stl
        export_assembled_stl(
            out_dir, n_ribs=n_ribs, thickness=args.t, stl_path=args.export_3d,
            tab_depth=args.tab_depth, top_margin=effective_top_margin,
        )

    # Preview
    if args.preview is not None:
        from .preview import preview_assembled
        save_path = None if args.preview == "show" else args.preview
        preview_assembled(
            out_dir, n_ribs=n_ribs, thickness=args.t, save_path=save_path,
            tab_depth=args.tab_depth, top_margin=effective_top_margin,
        )


if __name__ == "__main__":
    main()
