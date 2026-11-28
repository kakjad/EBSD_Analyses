"""
Reader for EDAX/TSL OIM .ang files (EBSD and TKD).
NanoMegas ASTAR (PED) exports also end in .ang but are refused; see ASTAR FILES below.

HOW TO USE (copy into main.py; main.py must sit in the top folder of this repo,
next to the file_readers folder; needs the packages numpy and pandas)

    from pathlib import Path

    from ebsd_analyses.file_readers.ang import read_ang

    DATA_DIR = Path(r"C:\\path\\to\\your\\data\\folder")      # folder with your .ang files

    scan = read_ang(DATA_DIR / "my_scan.ang")     # one row per map point
    print(scan.head())                            # first 5 points
    print(scan.attrs["phases"])                   # materials in the scan
    good = scan[scan["indexed"]]                  # only reliably indexed points

COLUMNS
  Core (the same in every reader of this package):
    phi1, PHI, phi2   Bunge Euler angles, radians (as stored in the .ang)
    x, y              position in µm (as stored in the .ang)
    phase             1 = first phase in scan.attrs["phases"], 2 = second, ...; 0 = none.
                      (OIM stores, as written in newer headers: "0 for single phase,
                      starting at 1 for multiphase, -1 for non-indexed". So a
                      single-phase file's 0 becomes 1; a multiphase file keeps
                      1, 2, ... and its 0 or -1 becomes 0 = none.)
    indexed           True where CI >= min_ci (default 0.1) and a phase was found.
                      Only a label: no points are removed.
  EDAX extras (as EDAX stores them; whichever columns the file's header lists):
    IQ                image quality, arbitrary units; EDAX scale, often in the thousands.
                      NOT the same scale as Bruker "pattern_quality".
    CI                confidence index, 0 to 1; how clearly the indexing vote was won.
    SEM               detector signal, arbitrary units.
    fit               fit angle, degrees; lower = better. Same meaning as Bruker "mad".
    extra_1, ...      further columns of files without a column list (e.g. PRIAS
                      signals), kept unnamed because their meaning is not stated.

FILE STRUCTURE
An .ang file has two parts:
- a header: every line starts with "#" (phase, lattice parameters,
  step size, grid type, and the list of columns)
- the data: one row per map point, columns separated by spaces

read_ang() checks each file before trusting it:
- it must not be a NanoMegas ASTAR export (see ASTAR FILES below)
- the grid must be square (SqrGrid) or hexagonal (HexGrid)
- the number of data columns must match the header's column list
- the number of points must match the header's grid size
- on a hexagonal grid, alternate rows must be shifted by half a step
- every phase number in the data must be listed in the header

HEXAGONAL GRIDS (HexGrid)
  Rows are 0.866 steps apart; every second row is shifted by half a step and
  usually has one point fewer. read_ang pads the shorter rows with one empty
  point (not indexed, no values) at the end, so every row has the same length
  and the table can be handled like a square grid. In that table the points
  to the left, right, above and below are all true nearest neighbours, exactly
  one step away, so KAM, grains and boundaries need no special treatment
  (they use 4 of the 6 hexagonal neighbours). scan.attrs["row_offset_um"]
  records the half-step shift; GND uses it for the kernel distance. Maps are
  drawn without the half-step shift (at most half a step out of place).

ASTAR FILES (precession electron diffraction in the TEM)
  NanoMegas ASTAR exports look like .ang files (header line "File created from
  ACOM RES results", then "TEM data"), but they differ from EDAX files:
  x and y are in nm, not µm; the header has no step size and no grid size;
  the "IQ" column holds ASTAR's index and the "CI" column its reliability / 100.
  Reading them here would make every length 1000x too large (GND 1000x too low).
  read_ang therefore stops with a message. Read them with read_ang from the
  sister repo TEM_Analyses (its ebsd_analyses/file_readers/ang.py): it returns this package's
  table (x, y in µm), so every analysis here works on it.

scan.attrs: grid type, step sizes, grid size, phases (name, formula, symmetry,
lattice constants), min_ci, the source file and the format.

KNOWN LIMITATIONS
- Files without a COLUMN_NOTES block: the first columns are taken to be the
  standard OIM ones in ANG_COLUMNS (as in every OIM version so far), and any
  further columns are called extra_1, extra_2, ... Fewer than 8 columns are
  refused.
- Multiphase files follow OIM's rule above. Very old files that number
  multiphase data from 0 cannot be told apart automatically; check that
  scan["phase"].value_counts() matches what you expect.
"""


import numpy as np
import pandas as pd

ANG_COLUMNS = ["phi1", "PHI","phi2","x","y","IQ","CI", "phase", "SEM","fit"]

def is_astar_export(header_lines):
    """True if the header is a NanoMegas ASTAR export (see ASTAR FILES at the top of this file)."""
    return any(line.startswith("File created from ACOM") or line == "TEM data" for line in header_lines)

def read_ang_header(file_path):
    """Return the header lines of an .ang file, without the leading '#'."""
    header_lines = []
    with open(file_path) as file:
        for line in file:
            if not line.startswith("#"):
                break
            header_lines.append(line[1:].strip())
    return header_lines

def parse_grid_info(header_lines):
    """Pull the grid description (type, step sizes, size) out of the header."""
    info = {}
    for line in header_lines:
        if ":" in line:
            key, value = line.split(":", 1)
            info[key.strip()] = value.strip()
    return {
        "grid": info["GRID"],
        "x_step": float(info["XSTEP"]),
        "y_step": float(info["YSTEP"]),
        "ncols_odd": int(info["NCOLS_ODD"]),
        "ncols_even": int(info["NCOLS_EVEN"]),
        "nrows": int(info["NROWS"]),
    }

# OIM's column descriptions -> the names used in the standard table
OIM_TO_STANDARD = {
    "phi1": "phi1", "PHI": "PHI", "phi2": "phi2",
    "x": "x", "y": "y",
    "IQ": "IQ", "CI": "CI", "Phase index": "phase",
    "SEM": "SEM", "Fit": "fit",
}


def parse_column_names(header_lines):
    """Column names from the header's COLUMN_NOTES block, as standard-table names."""
    names = []
    for line in header_lines:
        if line.startswith("Column "):
            description = line.split(":", 1)[1]       # "phi1 [radians]"
            name = description.split("[")[0].strip()  # "phi1"
            names.append(OIM_TO_STANDARD.get(name, name))
    return names

def parse_phases(header_lines):
    """Phases from the header: {phase number: {name, formula, symmetry, lattice_constants}}."""
    phases = {}
    current = None
    for line in header_lines:
        parts = line.split()
        if not parts:
            continue
        key = parts[0]
        if key == "Phase" and len(parts) == 2:
            current = int(parts[1])
            phases[current] = {}
        elif current is None:
            continue
        elif key == "MaterialName":
            phases[current]["name"] = " ".join(parts[1:])
        elif key == "Formula":
            phases[current]["formula"] = " ".join(parts[1:])
        elif key == "Symmetry":
            phases[current]["symmetry"] = int(parts[1])
        elif key == "LatticeConstants":
            phases[current]["lattice_constants"] = [float(v) for v in parts[1:7]]
    return phases

def oim_phase_numbers(stored, phases, file_path=""):
    """OIM's stored phase numbers -> core phase numbers (1 = first phase, 0 = none), following
    OIM's rule: "0 for single phase, starting at 1 for multiphase, -1 for non-indexed".
    Also used by the EDAX .edaxh5 reader (ebsd_analyses/file_readers/h5.py)."""
    stored = np.asarray(stored)
    if len(phases) == 1:
        phase = np.where(stored >= 0, stored + 1, 0)        # 0 -> 1 = the phase, -1 -> 0 = none
    else:
        phase = np.where(stored >= 1, stored, 0)            # 1, 2, ... kept; 0 and -1 -> none
    unknown = sorted(set(np.unique(phase).tolist()) - set(phases) - {0})
    if unknown:
        raise ValueError(f"{file_path}: phase numbers {unknown} in the data are not in the header {sorted(phases)}.")
    return phase


def pad_hex_rows(data, grid):
    """Hexagonal grid: pad the shorter rows with one empty point at the end so that every
    row has the same number of points (see HEXAGONAL GRIDS at the top of this file)."""
    n_rows, n_odd, n_even = grid["nrows"], grid["ncols_odd"], grid["ncols_even"]
    n_cols = max(n_odd, n_even)
    lengths = np.array([n_odd if r % 2 == 0 else n_even for r in range(n_rows)])
    row = np.repeat(np.arange(n_rows), lengths)
    col = np.arange(len(data)) - np.concatenate([[0], np.cumsum(lengths)[:-1]])[row]
    padded = pd.DataFrame(np.nan, index=np.arange(n_rows * n_cols), columns=data.columns)
    padded.iloc[row * n_cols + col] = data.to_numpy(dtype=np.float64)
    empty = padded["x"].isna().to_numpy()
    all_rows = np.repeat(np.arange(n_rows), n_cols)
    all_cols = np.tile(np.arange(n_cols), n_rows)
    first_x = data["x"].to_numpy()[np.concatenate([[0], np.cumsum(lengths)[:-1]])]   # x of each row's first point
    padded.loc[empty, "x"] = first_x[all_rows[empty]] + all_cols[empty] * grid["x_step"]
    padded.loc[empty, "y"] = all_rows[empty] * grid["y_step"]
    padded.loc[empty, ["phase", "CI"]] = -1.0
    padded["phase"] = padded["phase"].astype(int)
    return padded, float(first_x[1] - first_x[0]) if n_rows > 1 else 0.0


def read_ang(file_path, min_ci=0.1):
    """
    Read an .ang file into the standard table.

    file_path: path to the .ang file (text or a pathlib.Path)
    returns:   pandas DataFrame, one row per map point
    """
    header = read_ang_header(file_path)

    # First: refuse ASTAR (PED) exports, whose x, y are in nm (see ASTAR FILES at the top of this file)
    if is_astar_export(header):
        raise ValueError(
            f"{file_path} is a NanoMegas ASTAR (PED) export, not an EDAX file: its x, y are in nm and its "
            "header has no step size. Read it with read_ang from the TEM_Analyses repo instead; "
            "its table works with every analysis in this repo."
        )

    grid = parse_grid_info(header)

    # Check 1: only square and hexagonal grids are known
    if grid["grid"] not in ("SqrGrid", "HexGrid"):
        raise ValueError(f"{file_path}: unknown grid type {grid['grid']} (expected SqrGrid or HexGrid).")

    # Column names from the header; older .ang files have no COLUMN_NOTES block
    names = parse_column_names(header)
    data = pd.read_csv(file_path, sep=r"\s+", comment="#", header=None)
    if not names:
        if data.shape[1] < 8:
            raise ValueError(f"{file_path}: only {data.shape[1]} data columns and no column list in the header.")
        names = (ANG_COLUMNS + [f"extra_{k}" for k in range(1, data.shape[1] - len(ANG_COLUMNS) + 1)])[:data.shape[1]]

    # Check 2: every data row must have one value per column name
    if data.shape[1] != len(names):
        raise ValueError(
            f"{file_path}: the data has {data.shape[1]} columns, "
            f"but the header names {len(names)}: {names}"
        )
    data.columns = names

    # Check 3: the data must have exactly as many points as the header says
    # (rows 1, 3, 5, ... have NCOLS_ODD points, rows 2, 4, ... NCOLS_EVEN; equal on a square grid)
    expected_points = ((grid["nrows"] + 1) // 2) * grid["ncols_odd"] + (grid["nrows"] // 2) * grid["ncols_even"]
    if len(data) != expected_points:
        raise ValueError(
            f"{file_path}: found {len(data)} points, but the header describes "
            f"{grid['nrows']} rows of {grid['ncols_odd']} / {grid['ncols_even']} points = {expected_points}."
        )

    # Check 4 (hexagonal grids): pad the short rows; alternate rows must be shifted by half a step
    row_offset = 0.0
    if grid["grid"] == "HexGrid":
        data, row_offset = pad_hex_rows(data, grid)
        if abs(abs(row_offset) - 0.5 * grid["x_step"]) > 1e-3 * grid["x_step"]:
            raise ValueError(f"{file_path}: HexGrid rows are shifted by {row_offset} µm, "
                             f"not half a step ({0.5 * grid['x_step']} µm).")

    # Check 5: every phase number in the data must be in the header (OIM's rule, see the top of this file)
    phases = parse_phases(header)
    data["phase"] = oim_phase_numbers(data["phase"].to_numpy(), phases, file_path)

    # Core columns, the same in every reader of this package
    data["indexed"] = (data["CI"] >= min_ci) & (data["phase"] > 0)

    # Keep the scan's description with the data, for later analysis steps
    data.attrs.update(grid)
    data.attrs["row_offset_um"] = abs(row_offset)
    data.attrs["source_file"] = str(file_path)
    data.attrs["format"] = "EDAX OIM .ang"
    data.attrs["phases"] = phases
    data.attrs["min_ci"] = min_ci

    return data