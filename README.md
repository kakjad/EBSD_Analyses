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
| `depth_profiles` | cross-sections: finds the surface; KAM, GND, GROD, indexed fraction, LAGB/HAGB/Σ3 boundary density, Σ3 fraction and grain size (linear intercept) vs depth, with 95 % confidence intervals and the depth to which each is raised above the bulk |
| `sensitivity` | how robust the numbers are: orientation-noise floor of KAM/GND, effect of step size, and of every threshold (indexing limit, KAM limit, LAGB limit, Σ3 limit, grain and GOS thresholds, added noise) |
| `comparison` | several scans in one figure: distributions, bar charts, depth profiles (used by `compare_scans.py`) |

## Supported file formats

| Format | Reader |
|---|---|
| Bruker Esprit `.bcf` | `ebsd_analyses/file_readers/bruker_bcf.py` (reads the orientations directly from the binary file; verified against Esprit's own exports) |
| EDAX/TSL OIM `.ang`, square and hexagonal grids, single- and multiphase | `ebsd_analyses/file_readers/ang.py` |
| Bruker Esprit HDF5 export `.h5` / `.hdf5` | `ebsd_analyses/file_readers/h5.py` (gives the same table as the `.bcf` of the same scan) |
| EDAX APEX project `.edaxh5` (many maps per file) | `ebsd_analyses/file_readers/h5.py` (pick a map with `H5_MAP_NAME`; gives the same table as the `.ang` exported from it) |

**NanoMegas ASTAR (PED) `.ang` exports are not read here.** They store x, y in
nm and have no step size in the header, so `read_ang` stops with a message
instead of reading them 1000× too large. Read them with `read_ang` from the
sister repo TEM_Analyses: it returns the same table (x, y in µm), so every
analysis here works on it.

Oxford `.h5oina` and older EDAX `.h5` files are not read yet.

## Installation

You need Python (tested with 3.12). Install this toolkit into your Python
environment as a package, so that its analyses can be used from any folder,
for example from a repository for one paper:

```
pip install -e "C:\path\to\EBSD_Analyses"
```

`-e` ("editable") links the installed package to this folder: changes made
here, or pulled from GitHub, are used straight away without reinstalling. pip
also installs the packages this toolkit needs (listed in `pyproject.toml`, the
same as `requirements.txt`). In PyCharm, run the command in the **Terminal**
tab at the bottom of the window; it uses the project's interpreter.

To install straight from GitHub instead (e.g. on another computer):

```
pip install "git+https://github.com/kakjad/EBSD_Analyses"
```

After installing, any script can use it, e.g.
`from ebsd_analyses.kam.kam_map import kam_map`.
`main.py` also runs without installing, from this folder.

## Quick start: analyse one scan with `main.py`

1. Open `main.py`.
2. Under **SETTINGS**, set `DATA_FILE` to your `.bcf` or `.ang` file and
   `STRUCTURE` to `"fcc"` or `"bcc"`.
3. Under **WHICH ANALYSES TO RUN**, set each switch to `True` or `False`.
4. Run `main.py` (in PyCharm: right-click in the editor → **Run 'main'**).

Everything is saved to `results/<scan name>/`: PNG maps, CSV tables,
`summary.txt` with the key numbers **and every setting used**, so a run can be
repeated exactly, and `key_numbers.csv` (the same numbers as a table).

Line plots, histograms and bar charts are journal-ready: 5 × 5 in, Times New
Roman bold, inward ticks, 300 dpi PNG plus LZW-compressed TIFF.

### Cross-sections: depth profiles

Set `SURFACE_SIDE` (the map edge where the sample surface is), optionally
`BULK_DEPTH_UM` (a depth range of undeformed material), and switch on
`MAKE_DEPTH_PROFILES`. Always look at `surface_check.png` first: the red line
must follow the real surface.

## Comparing several scans: `compare_scans.py`

1. Run `main.py` on every scan with the same settings.
2. In `compare_scans.py`, list the result folders with a label for each.
3. Run it: grain-size and GOS distributions, a bar chart for every key
   number, and overlaid depth profiles go to `results/comparison/`.

## Using one analysis in your own script

Every module starts with a short **HOW TO USE** example. For instance:

```python
from pathlib import Path

from ebsd_analyses.file_readers.bruker_bcf import read_bcf
from ebsd_analyses.kam.kam_map import save_kam_map

scan = read_bcf(Path(r"C:\path\to\your\scan.bcf"))
save_kam_map(scan, "KAM.png", order=3)
```

## Repository layout

```
main.py           example pipeline with settings and on/off switches
compare_scans.py  compares the results of several main.py runs
requirements.txt  packages to install
pyproject.toml    makes this folder installable (see Installation)
ebsd_analyses/    the package itself:
  file_readers/   one reader per file format -> one common table
  crystal/        shared math and figure code (used by all analyses)
  ipf/ kam/ gnd/ quality/ grains/ grain_size/ grain_shape/ grod/ gos/ gam/
  recrystallization/ boundaries/ profiles/ lattice_rotation/ grain_averages/
  depth_profiles/ sensitivity/ comparison/
                  one package per analysis
```

## The common data table

Every reader returns a pandas table with the same **core columns**:
`phi1, PHI, phi2` (Bunge Euler angles, radians), `x, y` (µm), `phase`
(1 = first phase, 0 = none) and `indexed` (True/False, decided by each vendor's
own rule). Vendor-specific columns (EDAX `IQ, CI, fit`; Bruker
`pattern_quality, bands, mad`) are kept unchanged. The full description is in
`ebsd_analyses/file_readers/__init__.py`.

## Important notes

- **Orientation noise** raises KAM, GND, GAM and GOS everywhere. Compare scans
  measured the same way rather than absolute values from different set-ups.
  GND from KAM at neighbour order 1 is often noise-dominated; order 3 is the
  default in `main.py`. `MAKE_SENSITIVITY_CHECKS` tells you how much of your
  KAM/GND noise could explain, and whether GND falls as 1/step (noise).
- **Hexagonal-grid `.ang` files** are read as a table whose shorter rows get
  one empty point, so every left/right/up/down neighbour is a true nearest
  neighbour one step away; maps are drawn without the half-step row shift.
  Details at the top of `ebsd_analyses/file_readers/ang.py`.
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
