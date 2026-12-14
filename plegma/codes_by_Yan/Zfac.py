r"""Pack the raw propagator and vertices for one configuration into one HDF5 file.

Run:
    ~/code/.venv/bin/python Zfac.py --input ./run/0300 --output ./run/0300/vertices.h5 --L 32 --T 64

Output (--output)
-----------------
    lattice_shape                           (4,) = [L, L, L, T]
    data/<momentum>_conf_<cfg>/
        propagator/plus                     (12, 12)
        propagator/minus                    (12, 12)
        vertices/<channel>                  (n_components, 12, 12)

There is one data group per momentum. Examples of n_components:
    Channel       s  p  v   a   t
    Local         1  1  4   4   6
    Suffix D      4  4  16  16  24
    Suffix DD     12 12 48  48  72
    Suffix DDD    24 24 96  96  144

Run in parallel (one configuration ID per line in configurations.txt):
    xargs -r -I @ -P 4 ~/code/.venv/bin/python Zfac.py \
      --input ./run/@ --output ./run/@/vertices.h5 --L 32 --T 64 < configurations.txt > zfac_pack.log 2>&1 &
    tail -F zfac_pack.log
Each successful conversion adds one flag_cfg_done line.

File details
------------
The input is a completed configuration folder or a flat raw directory.
The packer sums vertices over insertion time. It divides every matrix by
L**3*T and each derivative vertex by an additional 4**order. It obtains the
minus propagator by gamma5 hermiticity. All matrices are complex and in the
native twisted basis. The vertices are unamputated.
Row and column indices are 3*spin + colour. Components are gamma-first,
with derivative tuples varying fastest in x,y,z,t order. Vector and axial
components use x,y,z,t; tensor pairs use xy,xz,yz,tx,ty,tz. The optional
DDD_partial input uses 36 ordered derivative tuples with two distinct axes.
"""

import argparse
from itertools import permutations, product
from pathlib import Path
import re

import h5py
import numpy as np


SPIN_COLOR = (4, 4, 3, 3)
DIRECTIONS = range(4)  # x, y, z, t
SAMPLE_TAG = re.compile(r"px(-?\d+)py(-?\d+)pz(-?\d+)pt(-?\d+)_conf_(?P<configuration>\d+)")
ORDERED_DIRECTIONS = {
    order: tuple(permutations(DIRECTIONS, order))
    for order in (0, 1, 2, 3)  # Local, one-, two-, and three-derivative operators.
}
PARTIAL_DIRECTIONS = tuple(dirs for dirs in product(DIRECTIONS, repeat=3)
                           if len(set(dirs)) == 2)
VERTEX_INPUTS = (
    # Raw filename prefix, HDF5 operator, output suffix, derivative order, axis tuples
    ("Vloc", "Local", "", 0, ORDERED_DIRECTIONS[0]),
    ("VoneD", "OneD", "D", 1, ORDERED_DIRECTIONS[1]),
    ("VtwoD", "TwoD", "DD", 2, ORDERED_DIRECTIONS[2]),
    ("VthreeD", "ThreeD", "DDD", 3, ORDERED_DIRECTIONS[3]),
    ("VthreeD_partial_diagonal", "ThreeD", "DDD_partial", 3, PARTIAL_DIRECTIONS),
)
INSERTION_SLOTS = {
    "s": {(): 0},
    "p": {(): 5},
    "v": {(i,): slot for i, slot in enumerate(range(1, 5))},
    "a": {(i,): slot for i, slot in enumerate(range(6, 10))},
    # The last three slots are S41, S42, S43, with the temporal index first.
    "t": {(0, 1): 10, (0, 2): 11, (1, 2): 12, (3, 0): 13, (3, 1): 14, (3, 2): 15},
}
gamma5 = np.eye(4)[[2, 3, 0, 1]]
IDENTITY_COLOR = np.eye(3)


def spin_color_matrix(data):
    # PLEGMA stores (spin_left, spin_right, colour_left, colour_right, ...).
    axes = (0, 2, 1, 3, *range(4, data.ndim))
    return data.transpose(axes).reshape(12, 12, *data.shape[4:])


def read_propagators(path, volume):
    real, imag = np.loadtxt(path, usecols=(5, 6), unpack=True)
    plus = spin_color_matrix((real + 1j * imag).reshape(SPIN_COLOR)) / volume
    gamma5_spin_colour = np.kron(gamma5, IDENTITY_COLOR)
    minus = gamma5_spin_colour @ plus.conj().T @ gamma5_spin_colour
    return {"plus": plus, "minus": minus}


def read_vertices(path, operator, derivative_order, derivative_directions, time_extent, volume):
    with h5py.File(path, "r") as file:
        dataset = file[f"sx00sy00sz00st00/{operator}/threep"]
        # Raw axes are time, momentum transfer, spin/colour, derivatives, gamma, real/imag.
        derivative_shape = (len(derivative_directions),) if derivative_order else ()
        expected = (time_extent, 1, *SPIN_COLOR, *derivative_shape, 16, 2)
        if dataset.shape != expected:
            raise ValueError(f"{path}: expected {expected}, got {dataset.shape}")
        summed = dataset[:, 0].sum(axis=0)

    matrices = spin_color_matrix(summed[..., 0] + 1j * summed[..., 1]) / (volume * 4**derivative_order)
    if derivative_order == 0:
        # Give local vertices one slot so all orders share the component layout.
        matrices = matrices[..., None, :]
    return {
        channel: np.stack([matrices[..., derivative_slot, gamma_slot]
                           for gamma_slot in gamma_slots.values()
                           for derivative_slot in range(len(derivative_directions))])
        for channel, gamma_slots in INSERTION_SLOTS.items()
    }


def read_sample(propagator_path, tag, time_extent, volume):
    propagators = read_propagators(propagator_path, volume)
    vertices = {}
    for prefix, operator, suffix, derivative_order, directions in VERTEX_INPUTS:
        path = propagator_path.parent / f"{prefix}_{tag}.h5"
        if not path.is_file():
            continue
        channels = read_vertices(path, operator, derivative_order, directions, time_extent, volume)
        vertices.update({channel + suffix: components for channel, components in channels.items()})
    if not vertices:
        raise FileNotFoundError(f"No vertex files found for {tag} in {propagator_path.parent}")
    return propagators, vertices


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path, help="One configuration directory or its flat raw files directory")
    parser.add_argument("--output", required=True, type=Path, help="New HDF5 file")
    parser.add_argument("--L", required=True, type=int, help="Spatial lattice extent")
    parser.add_argument("--T", required=True, type=int, help="Temporal lattice extent")
    args = parser.parse_args()
    if min(args.L, args.T) <= 0:
        parser.error("L and T must be positive")

    raw_dir = args.input
    if (args.input / "raw").is_dir():
        if not (args.input / "flagFinish").is_file():
            parser.error(f"Unfinished configuration: {args.input}")
        raw_dir = args.input / "raw"

    samples = []
    configurations = set()
    for path in sorted(raw_dir.glob("GpropMom_*.dat")):
        tag = path.stem.removeprefix("GpropMom_")
        match = SAMPLE_TAG.fullmatch(tag)
        if match is None:
            parser.error(f"Unexpected propagator filename: {path.name}")
        configurations.add(match["configuration"])
        samples.append((tag, path))
    if not samples:
        parser.error(f"No GpropMom_*.dat files in {raw_dir}. Supply one configuration directory.")
    if len(configurations) != 1:
        parser.error(f"Expected one configuration in {raw_dir}, found {', '.join(sorted(configurations))}")

    volume = args.L**3 * args.T
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.output, "x") as output:
        output.create_dataset("lattice_shape", data=[args.L, args.L, args.L, args.T])
        for tag, propagator_path in samples:
            propagators, vertices = read_sample(propagator_path, tag, args.T, volume)

            sample = output.create_group(f"data/{tag}")
            for mass_sign, values in propagators.items():
                sample.create_dataset(f"propagator/{mass_sign}", data=values)
            for channel, values in vertices.items():
                sample.create_dataset(f"vertices/{channel}", data=values)
    configuration = next(iter(configurations))
    print(f"flag_cfg_done: {configuration}", flush=True)


if __name__ == "__main__":
    main()
