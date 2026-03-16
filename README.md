# ribmold

Generate laser-cuttable plywood rib molds from an STL glass form. Designed for glass blowing — you provide the shape you want to blow, and ribmold produces DXF files for all the pieces you need to laser cut and assemble into a mold.

## How it works

1. **Slice** an STL model of the desired glass form into radial cross-sections
2. **Generate** a rib profile from each cross-section, with tabs for structural connection
3. **Build** a slotted base plate and top ring that hold the ribs at the correct angles
4. **Optionally split** the mold into two halves with a hinge/latch mechanism so it can open like a clamshell to release the solidified glass

The output is a set of DXF files ready for laser cutting, plus optional 3D STL and PNG previews of the assembled mold.

## Example

Starting from an STL of a milk jug form:

![Input glass form](images/input_stl.png)

ribmold generates a rib mold with 14 radial ribs, a base plate, and a top ring — split into hinged halves:

![Assembled rib mold](images/assembled_mold.png)

All pieces laid out in a single DXF for laser cutting (14 ribs, 2 base plate halves, 1 shim, 2 top ring halves):

![Laser cut layout](images/laser_layout.png)

## Installation

Requires Python 3.10+. Install with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Or with pip:

```bash
pip install -e .
```

## Usage

```bash
uv run python -m ribmold <input.stl> [options]
```

### Basic (monolithic mold)

```bash
uv run python -m ribmold examples/milk_jug.stl -n 14 -t 6.0 --margin 15 --top-ring -o output/
```

### With hinge (clamshell mold)

```bash
uv run python -m ribmold examples/milk_jug.stl \
  -n 14 -t 6.0 --margin 15 --top-margin 0 --tab-depth 15 \
  --top-ring --hinge -o output/ \
  --export-3d output/assembled_mold.stl \
  --preview output/preview.png
```

### Options

| Flag | Description | Default |
|------|-------------|---------|
| `-n` | Number of radial ribs | 14 |
| `-t` | Plywood thickness (mm) | 6.0 |
| `--margin` | Extra material beyond glass profile (mm) | 15.0 |
| `--top-margin` | Extra material above glass rim (mm, 0 = open top) | same as `--margin` |
| `--tab-depth` | Tab length into base plate (mm) | 15.0 |
| `--top-ring` | Generate a top ring | off |
| `--ring-width` | Top ring overlap width (mm) | 15.0 |
| `--hinge` | Split into two halves with hinge/latch | off |
| `--export-3d` | Export assembled mold as STL | off |
| `--preview` | Save or show 3D preview (pass a path, or omit for interactive) | off |
| `-o` | Output directory | `./output` |

## Output files

**Monolithic mode:**
- `rib.dxf` — single rib template (cut N copies)
- `base_plate.dxf` — slotted base plate
- `top_ring.dxf` — slotted top ring (if `--top-ring`)

**Hinge mode** (`--hinge`):
- `rib.dxf` — single rib template (cut N copies)
- `base_plate_A.dxf` / `base_plate_B.dxf` — base plate halves with ears and dowel holes
- `base_plate_B_shim.dxf` — shim to sit on top of half B for a flush floor
- `top_ring_A.dxf` / `top_ring_B.dxf` — top ring halves
- `all_pieces.dxf` — all pieces laid out for laser cutting in a single file

## Hinge mechanism

The mold splits along a diameter midway between two ribs. Each half gets small rectangular ears that extend past the split line. In assembly, the two halves sit at slightly different heights so the ears overlap and stack. A vertical dowel pin through the overlapping ears on one side acts as a hinge pivot; a removable pin on the opposite side acts as a latch.

The base plate B-side sits one plywood thickness lower, so a shim piece (with matching rib slots and ear cutouts) stacks on top to keep the floor flush.

## Assembly

1. Laser cut all pieces from the `all_pieces.dxf` file
2. Slide ribs into the base plate slots (7 per half in hinge mode)
3. Slide the top ring down onto the ribs from above
4. Insert dowel pins through the ear holes to hinge and latch the halves together
5. Blow glass inside the assembled mold
6. Remove latch pin, swing open, extract glass
