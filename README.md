# EBSD_Analyses

Python tools for EBSD/TKD orientation-map analysis: IPF maps, KAM, GND density,
grains, grain boundaries and more, built on published methods. Each analysis is
its own small package, so you can run all of them with one script or use just
the one you need.

## What it does

| Package | Output |
|---|---|
| `quality` | maps of pattern quality / IQ, MAD / CI / fit, phase, indexed points |
| `ipf` | IPF-X, IPF-Y, IPF-Z colour maps and the colour key |
| `kam` | kernel average misorientation (KAM) map |
| `gnd` | GND density estimated from KAM |
| `grains` | grain segmentation and grain map |
| `grain_size` | equivalent circle diameters, size histograms (number- and area-weighted) |
| `grain_shape` | aspect ratio and elongation direction (ellipse fit) |
| `grod` | grain reference orientation deviation (GROD) map |
| `gos` | grain orientation spread (GOS) |
| `gam` | grain average misorientation (GAM) |
| `recrystallization` | recrystallised vs deformed grains (GOS threshold), area fraction |
| `boundaries` | boundary map (low-angle, high-angle, Σ3, Σ9) and misorientation angle distribution |
| `profiles` | misorientation profile along a line (point-to-point and point-to-origin) |
| `lattice_rotation` | lattice rotation angle relative to a reference region |
| `grain_averages` | KAM and GND averaged per grain |

## Supported file formats

| Format | Reader |
|---|---|
| Bruker Esprit `.bcf` | `file_readers/bruker_bcf.py` (reads the orientations directly from the binary file; verified against Esprit's own exports) |
| EDAX/TSL OIM `.ang` (also NanoMegas ASTAR exports) | `file_readers/ang.py` |

HDF5 formats (Bruker `.h5`, EDAX `.edaxh5`, Oxford `.h5oina`) are planned.

## Installation

You need Python (tested with 3.12) and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

In PyCharm you can instead add them one by one under
**Settings → Project Structure → Packages**.

## Quick start: analyse one scan with `main.py`

1. Open `main.py`.
2. Under **SETTINGS**, set `DATA_FILE` to your `.bcf` or `.ang` file and
   `STRUCTURE` to `"fcc"` or `"bcc"`.
3. Under **WHICH ANALYSES TO RUN**, set each switch to `True` or `False`.
4. Run `main.py` (in PyCharm: right-click in the editor → **Run 'main'**).

Everything is saved to `results/<scan name>/`: PNG maps, CSV tables, and
`summary.txt` with the key numbers **and every setting used**, so a run can be
repeated exactly.

## Using one analysis in your own script

Every module starts with a short **HOW TO USE** example. For instance:

```python
from pathlib import Path

from file_readers.bruker_bcf import read_bcf
from kam.kam_map import save_kam_map

scan = read_bcf(Path(r"C:\path\to\your\scan.bcf"))
save_kam_map(scan, "KAM.png", order=3)
```

## Repository layout

```
main.py              example pipeline with settings and on/off switches
requirements.txt     packages to install
file_readers/        one reader per file format -> one common table
crystal/             shared math and figure code (used by all analyses)
ipf/ kam/ gnd/ quality/ grains/ grain_size/ grain_shape/ grod/ gos/ gam/
recrystallization/ boundaries/ profiles/ lattice_rotation/ grain_averages/
                     one package per analysis
```

## The common data table

Every reader returns a pandas table with the same **core columns**:
`phi1, PHI, phi2` (Bunge Euler angles, radians), `x, y` (µm), `phase`
(1 = first phase, 0 = none) and `indexed` (True/False, decided by each vendor's
own rule). Vendor-specific columns (EDAX `IQ, CI, fit`; Bruker
`pattern_quality, bands, mad`) are kept unchanged. The full description is in
`file_readers/__init__.py`.

## Important notes

- **Orientation noise** raises KAM, GND, GAM and GOS everywhere. Compare scans
  measured the same way rather than absolute values from different set-ups.
  GND from KAM at neighbour order 1 is often noise-dominated; order 3 is the
  default in `main.py`.
- **IPF colours** use the TSL colour key (via orix). They can differ slightly
  from Bruker Esprit's colours in the middle of the triangle; the corners agree.
- **The indexed limit** (`MIN_CI` for `.ang`; Esprit's own band/MAD limits for
  `.bcf`) decides which points every analysis uses. Check the `quality` maps
  first.
- **Sample reference frame:** each vendor uses its own x/y convention, and
  `.bcf` positions follow Esprit's (x runs negative). Analyses that depend on
  in-plane *directions* (Nye-tensor GND, rotation components about x/y/z,
  Schmid factors) are deliberately **not included yet**, until the frame has
  been verified. Everything included uses misorientation angles only (and IPF-Z),
  which do not depend on it.
- **Grains** are separated at 15° by default, so Σ3 twins count as separate
  grains. For single-crystal samples, raise `MIN_GRAIN_POINTS`.

## Data

No measurement data is included in this repository. `.gitignore` blocks raw
data files (`.bcf`, `.ang`, `.h5`, ...) and the `results/` folder, so they
cannot be committed by accident.

## License

The code is released under the GNU General Public License v3.0; see `LICENSE`.
