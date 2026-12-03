"""Importers for common EM data file formats (Touchstone, far-field CSV)."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from apab.core.schemas import MeasurementProvenance

# ── Touchstone import ──


_FREQ_MULTIPLIERS: dict[str, float] = {
    "HZ": 1.0,
    "KHZ": 1.0e3,
    "MHZ": 1.0e6,
    "GHZ": 1.0e9,
}


def _parse_option_line(line: str) -> tuple[float, str, str, float]:
    """Parse the Touchstone option line.

    Returns (freq_multiplier, param_type, data_format, z0).
    """
    # Strip leading '#' and normalise whitespace
    tokens = line.lstrip("#").upper().split()

    # Defaults per Touchstone spec
    freq_unit = "GHZ"
    param_type = "S"
    data_format = "MA"
    z0 = 50.0

    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in _FREQ_MULTIPLIERS:
            freq_unit = tok
        elif tok in {"S", "Y", "Z", "H", "G"}:
            param_type = tok
        elif tok in {"RI", "MA", "DB"}:
            data_format = tok
        elif tok == "R":
            idx += 1
            if idx < len(tokens):
                z0 = float(tokens[idx])
        idx += 1

    return _FREQ_MULTIPLIERS[freq_unit], param_type, data_format, z0


def _values_to_complex(v1: float, v2: float, data_format: str) -> complex:
    """Convert a pair of raw values to a complex number."""
    if data_format == "RI":
        return complex(v1, v2)
    elif data_format == "MA":
        mag = v1
        angle_rad = math.radians(v2)
        return complex(mag * math.cos(angle_rad), mag * math.sin(angle_rad))
    elif data_format == "DB":
        mag = 10.0 ** (v1 / 20.0)
        angle_rad = math.radians(v2)
        return complex(mag * math.cos(angle_rad), mag * math.sin(angle_rad))
    else:
        raise ValueError(f"Unknown Touchstone data format: {data_format}")


def write_touchstone(
    filepath: str | Path,
    freqs_hz: Any,
    s_matrices: Any,
    z0: float = 50.0,
) -> str:
    """Write S-parameters to a Touchstone v1 file in RI format, frequency in Hz.

    The extension is set to ``.s<N>p`` for the port count. 2-port data is
    written in the order the format requires (N11 N21 N12 N22), so
    :func:`import_touchstone` reads it back unchanged. Returns the path
    written.
    """
    mats = [np.atleast_2d(np.asarray(m, dtype=complex)) for m in s_matrices]
    freqs = [float(f) for f in freqs_hz]
    if not mats or len(mats) != len(freqs):
        raise ValueError("need one S-matrix per frequency")
    n_ports = mats[0].shape[0]
    if any(m.shape != (n_ports, n_ports) for m in mats):
        raise ValueError("all S-matrices must be square with the same port count")

    path = Path(filepath).with_suffix(f".s{n_ports}p")
    lines = [f"! Written by apab ({n_ports}-port)", f"# HZ S RI R {z0:g}"]
    def pairs(vals: Any) -> str:
        return " ".join(f"{v.real:.12g} {v.imag:.12g}" for v in vals)

    for f, m in zip(freqs, mats):
        if n_ports <= 2:
            order = [m[0, 0], m[1, 0], m[0, 1], m[1, 1]] if n_ports == 2 else [m[0, 0]]
            lines.append(f"{f:.12g} {pairs(order)}")
            continue
        # 3+ ports: one matrix row per line group, at most 4 pairs per line.
        for row in range(n_ports):
            for start in range(0, n_ports, 4):
                chunk = pairs(m[row, start : start + 4])
                prefix = f"{f:.12g} " if row == 0 and start == 0 else ""
                lines.append(prefix + chunk)
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def import_touchstone(filepath: str | Path) -> dict[str, Any]:
    """Parse a Touchstone (.s1p, .s2p, .sNp) file.

    Parameters
    ----------
    filepath:
        Path to the Touchstone file.

    Returns
    -------
    dict
        ``"freqs"`` -- list of frequencies in Hz.
        ``"s_params"`` -- list of 2-D numpy arrays (n_ports x n_ports complex)
        per frequency point.
        ``"n_ports"`` -- number of ports.
        ``"z0"`` -- reference impedance.
        ``"comments"`` -- list of comment strings.
    """
    filepath = Path(filepath)

    # Determine number of ports from extension
    ext = filepath.suffix.lower()
    match = re.match(r"\.s(\d+)p", ext)
    if match:
        n_ports = int(match.group(1))
    else:
        raise ValueError(f"Cannot determine port count from extension: {ext}")

    comments: list[str] = []
    freq_mult = 1.0e9
    data_format = "MA"
    z0 = 50.0
    option_found = False

    raw_data_lines: list[str] = []

    with open(filepath) as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("!"):
                comments.append(stripped.lstrip("!").strip())
                continue
            if stripped.startswith("#"):
                freq_mult, _, data_format, z0 = _parse_option_line(stripped)
                option_found = True
                continue
            # Data line -- may be a continuation line for multi-port files
            raw_data_lines.append(stripped)

    if not option_found:
        # Touchstone spec defaults
        freq_mult = 1.0e9
        data_format = "MA"
        z0 = 50.0

    # Concatenate all numeric tokens from data lines
    all_tokens: list[float] = []
    for dl in raw_data_lines:
        # Remove inline comments (some files use '!' mid-line)
        if "!" in dl:
            dl = dl[: dl.index("!")]
        all_tokens.extend(float(t) for t in dl.split())

    # Each frequency point has: 1 freq value + n_ports*n_ports*2 data values
    values_per_point = 1 + n_ports * n_ports * 2
    n_freq = len(all_tokens) // values_per_point

    if n_freq == 0:
        raise ValueError("No data points found in Touchstone file.")

    freqs: list[float] = []
    s_params: list[np.ndarray] = []

    for i in range(n_freq):
        offset = i * values_per_point
        freq_hz = all_tokens[offset] * freq_mult
        if freqs and freq_hz <= freqs[-1]:
            # Frequencies increase through the network data; a 2-port noise
            # parameter block starts at the first one that does not.
            break
        freqs.append(freq_hz)

        s_matrix = np.zeros((n_ports, n_ports), dtype=complex)
        data_offset = offset + 1

        for pos in range(n_ports * n_ports):
            pair_idx = data_offset + pos * 2
            v1 = all_tokens[pair_idx]
            v2 = all_tokens[pair_idx + 1]
            # Touchstone v1 writes 2-port data as N11 N21 N12 N22 (column
            # order); every other port count is row order.
            if n_ports == 2:
                row, col = pos % 2, pos // 2
            else:
                row, col = divmod(pos, n_ports)
            s_matrix[row, col] = _values_to_complex(v1, v2, data_format)

        s_params.append(s_matrix)

    return {
        "freqs": freqs,
        "s_params": s_params,
        "n_ports": n_ports,
        "z0": z0,
        "comments": comments,
    }


# ── Far-field CSV import ──


def import_farfield_csv(filepath: str | Path) -> dict[str, Any]:
    """Parse a far-field CSV file with columns theta_deg, phi_deg, gain_dB.

    The file may contain comment lines starting with ``#`` which are captured
    in the returned metadata dictionary.

    Parameters
    ----------
    filepath:
        Path to the CSV file.

    Returns
    -------
    dict
        ``"theta_deg"`` -- list of theta values (degrees).
        ``"phi_deg"`` -- list of phi values (degrees).
        ``"gain_db"`` -- list of gain values (dB).
        ``"metadata"`` -- dict of metadata extracted from header comments.
    """
    filepath = Path(filepath)

    theta_deg: list[float] = []
    phi_deg: list[float] = []
    gain_db: list[float] = []
    metadata: dict[str, str] = {}

    with open(filepath, newline="") as fh:
        # Consume leading comment lines
        lines: list[str] = []
        for raw_line in fh:
            stripped = raw_line.strip()
            if stripped.startswith("#"):
                # Try to extract key=value or key: value metadata
                comment_body = stripped.lstrip("#").strip()
                if ":" in comment_body:
                    key, _, val = comment_body.partition(":")
                    metadata[key.strip()] = val.strip()
                elif "=" in comment_body:
                    key, _, val = comment_body.partition("=")
                    metadata[key.strip()] = val.strip()
                continue
            lines.append(stripped)

        reader = csv.DictReader(lines)
        for row in reader:
            # Support common column-name variations
            theta_key = _find_key(row, ["theta_deg", "theta", "Theta_deg", "Theta"])
            phi_key = _find_key(row, ["phi_deg", "phi", "Phi_deg", "Phi"])
            gain_key = _find_key(row, ["gain_dB", "gain_db", "Gain_dB", "gain", "Gain"])

            theta_deg.append(float(row[theta_key]))
            phi_deg.append(float(row[phi_key]))
            gain_db.append(float(row[gain_key]))

    return {
        "theta_deg": theta_deg,
        "phi_deg": phi_deg,
        "gain_db": gain_db,
        "metadata": metadata,
    }


def _find_key(row: dict[str, Any], candidates: list[str]) -> str:
    """Return the first matching key from *candidates* present in *row*."""
    for key in candidates:
        if key in row:
            return key
    raise KeyError(
        f"None of the expected column names {candidates} found in CSV header. "
        f"Available columns: {list(row.keys())}"
    )


def sidecar_path(data_path: str | Path) -> Path:
    """The provenance sidecar path for a measured dataset."""
    data_path = Path(data_path)
    return data_path.with_name(data_path.stem + ".meta.yaml")


def load_provenance(data_path: str | Path) -> MeasurementProvenance:
    """Load and validate the measurement-contract sidecar for *data_path*.

    Raises FileNotFoundError when the sidecar is absent — per the
    contract, a tool treating data as measured must refuse it.
    """
    import yaml

    from apab.core.schemas import MeasurementProvenance

    path = sidecar_path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"no provenance sidecar {path.name} next to {Path(data_path).name}; "
            "measured datasets require one (see docs/measurement-contract.md)"
        )
    raw = yaml.safe_load(path.read_text()) or {}
    return MeasurementProvenance(**raw)
