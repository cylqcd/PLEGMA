"""Average, amputate and project the connected vertices to obtain RI'/MOM
estimates at the input mass pair and lattice momenta.

Run:
    ~/code/.venv/bin/python Zfac_RIMOM.py run/*/vertices.h5 --output ri_mom.h5

Output (--output)
-----------------
    lattice_shape                            (4,) = [L, L, L, T]
    ri_mom/<momentum>/
        k_xyzt                               (4,)  sine momentum
        configurations                       (N_cfg,)
        omitted_configurations               (N_bins, bin_size)
        <channel>/
            projector                        ()    projector family number
            projected_vertex                 ()    full-sample projection
            projected_vertex_jackknife       (N_bins,)
            projected_vertex_error           ()
            Z                                ()    full-sample Z
            Z_jackknife                      (N_bins,)
            Z_error                          ()

File details
------------
Use inputs for one ensemble and sea/valence mass pair. Each momentum has its
own group, for example ri_mom/px4py4pz4pt11. Shape () denotes a scalar.
The q channel stores Z_q as Z, with its jackknife quantities and projector.
For each operator channel, Z is Z_q divided by the projected vertex.
The amputation matrices are intermediate arrays; the file stores projections.
There is one replica per omitted bin (one configuration by default).
With one configuration or --no-jackknife, replica, error and omission
datasets are absent. The _jk arrays in memory put the full sample first.
Use --list-projectors to see the defaults and --projector v=2 to override one.
"""

import argparse
from collections import defaultdict
from itertools import combinations, permutations
from math import factorial
from pathlib import Path

import h5py
import numpy as np

from Zfac import DIRECTIONS, IDENTITY_COLOR, INSERTION_SLOTS, SAMPLE_TAG, VERTEX_INPUTS, gamma5


PAIRS = tuple(combinations(DIRECTIONS, 2))
COMPLEMENTS = {pair: tuple(i for i in DIRECTIONS if i not in pair) for pair in PAIRS}
DISTINCT_DERIVATIVE_ORDERS = {"vDD": 2, "aDD": 2, "vDDD": 3, "aDDD": 3}
PARTIALLY_DIAGONAL_INPUTS = {
    "vDDD2": ("vDDD", "vDDD_partial"),
    "aDDD2": ("aDDD", "aDDD_partial"),
}

# UKQCD gamma matrices in PLEGMA's x, y, z, t order.
gamma = np.array([
    [[0, 0, 0, 1j], [0, 0, 1j, 0], [0, -1j, 0, 0], [-1j, 0, 0, 0]],
    [[0, 0, 0, 1], [0, 0, -1, 0], [0, -1, 0, 0], [1, 0, 0, 0]],
    [[0, 0, 1j, 0], [0, 0, 0, -1j], [-1j, 0, 0, 0], [0, 1j, 0, 0]],
    np.diag([1, 1, -1, -1]),
])
sigma = (gamma[:, None] @ gamma[None, :] - gamma[None, :] @ gamma[:, None]) / 2

# Default projector choices and the supported alternatives.
PROJECTORS = {
    "q": 2,                              # 1 or 2
    "s": 1, "p": 1,                      # 1
    "v": 3, "a": 3, "t": 3, "tp": 3,     # 1 through 4
    "vDd": 1, "vDnd": 1, "aDd": 1, "aDnd": 1,
    "tDd": 1, "tDnd": 1, "tpDd": 1, "tpDnd": 1,
    "vDD": 1, "aDD": 1, "vDDD": 1, "aDDD": 1,
    "vDDD2": 4, "aDDD2": 4,
}
MAX_FAMILY = dict.fromkeys(PROJECTORS, 2) | {
    "s": 1, "p": 1, "v": 4, "a": 4, "t": 4, "tp": 4, "vDDD2": 4, "aDDD2": 5,
}


def ri_mom(propagators_jk, vertices_jk, k, families):
    """Amputate and project the averaged propagators and vertices for each sample."""
    # Axis 0 is the sample (full ensemble first). Propagator axis 1 selects the mass sign.
    minus_inverse = np.linalg.inv(propagators_jk[:, 0])
    plus_inverse = np.linalg.inv(propagators_jk[:, 1])

    k = np.where(np.abs(k) < 1e-14, 0, k)
    active = k != 0
    if not active.any():
        raise ValueError("The quark-field projector requires nonzero lattice momentum")
    if families["q"] == 1:
        q = -1j * np.einsum("i,ijk->jk", k, gamma) / (k @ k)
    else:
        q = -1j * np.mean(gamma[active] / k[active, None, None], axis=0)
    zq = np.einsum("sij,ji->s", (minus_inverse + plus_inverse) / 2,
                   np.kron(q, IDENTITY_COLOR)).real / 12

    vertices = operator_components(vertices_jk)
    born = operator_components(tree_level_vertices(k, vertices_jk))
    results = {"q": {"Z": zq}}
    for channel, green_function in vertices.items():
        family = families[channel]
        try:
            with np.errstate(divide="raise", invalid="raise"):
                if family == 1:
                    projector = tree_level_projector(born[channel][0])
                else:
                    projector = ALTERNATIVE_PROJECTORS[channel](channel, family, k)
        except FloatingPointError:
            print(f"Projector {channel}={family} is undefined at k={k}")
            projected = np.full(len(zq), np.nan)
        else:
            amputated = minus_inverse[:, None] @ green_function @ plus_inverse[:, None]
            # Sum the spin-colour trace over operator components c, separately for each average s.
            projected = np.einsum("scij,cji->s", amputated, np.kron(projector, IDENTITY_COLOR)).real / 12
        z = np.divide(zq, projected, out=np.full_like(zq, np.nan), where=projected != 0)
        results[channel] = {"projected_vertex": projected, "Z": z}
    return results


def tensor_component(tensor, i, j, dirs):
    key = (i, j, *dirs)
    if key in tensor:
        return tensor[key]
    return -tensor[(j, i, *dirs)]


def derivative_tensors(result, tensor, channel):
    """Form the (pseudo)tensor one-derivative representations."""
    diagonal, off_diagonal = [], []
    for i in DIRECTIONS:
        others = [j for j in DIRECTIONS if j != i]
        trace = sum(tensor(i, j, (j,)) for j in others) / 3
        diagonal.extend(tensor(i, j, (j,)) - trace for j in others)
        off_diagonal.extend((tensor(i, j, (k,)) + tensor(i, k, (j,))) / 2
                            for j, k in combinations(others, 2))
    result[channel + "Dd"] = diagonal
    result[channel + "Dnd"] = off_diagonal


def tree_level_vertices(k, measured_vertices):
    """Build tree-level matrices in the same component order as the measured data."""
    insertion = {"s": np.eye(4), "p": gamma5, "v": gamma, "a": gamma5 @ gamma, "t": -1j * sigma}
    vertices = {}
    for _, _, suffix, _, derivative_axes in VERTEX_INPUTS:
        derivative = [np.prod([1j * k[i] for i in axes]) for axes in derivative_axes]
        for channel, gamma_axes in INSERTION_SLOTS.items():
            name = channel + suffix
            if name in measured_vertices:
                matrices = [insertion[channel][axes] * factor for axes in gamma_axes
                            for factor in derivative]
                vertices[name] = np.array(matrices)[None, ...]
    return vertices


def operator_components(vertices):
    """Combine the raw gamma and derivative slots into the operators we project."""
    blocks = {}
    for _, _, suffix, _, derivative_axes in VERTEX_INPUTS:
        for channel, gamma_axes in INSERTION_SLOTS.items():
            name = channel + suffix
            if name in vertices:
                labels = [g + d for g in gamma_axes for d in derivative_axes]
                blocks[name] = dict(zip(labels, np.moveaxis(vertices[name], 1, 0), strict=True))
    result = {}
    for name in ("s", "p"):
        if name in blocks:
            result[name] = [blocks[name][()]]
    for name in ("v", "a"):
        if name in blocks:
            result[name] = [blocks[name][(axis,)] for axis in DIRECTIONS]

    def dual(tensor, i, j, dirs=()):
        # With x,y,z,t order, sigma_ij gamma5 = -epsilon_ijkl sigma_kl.
        if i > j:
            return -dual(tensor, j, i, dirs)
        k, l = COMPLEMENTS[i, j]
        return (-1)**(i + j) * tensor_component(tensor, k, l, dirs)

    if "t" in blocks:
        result["t"] = [tensor_component(blocks["t"], i, j, ()) for i, j in PAIRS]
        result["tp"] = [dual(blocks["t"], i, j) for i, j in PAIRS]

    for name in ("v", "a"):
        channel = name + "D"
        if channel not in blocks:
            continue
        values = blocks[channel]
        trace = sum(values[i, i] for i in DIRECTIONS) / 4
        result[name + "Dd"] = [values[i, i] - trace for i in DIRECTIONS]
        result[name + "Dnd"] = [(values[i, j] + values[j, i]) / 2 for i, j in PAIRS]
    if "tD" in blocks:
        tensor = blocks["tD"]
        derivative_tensors(result, lambda i, j, dirs: tensor_component(tensor, i, j, dirs), "t")
        derivative_tensors(result, lambda i, j, dirs: dual(tensor, i, j, dirs), "tp")

    def symmetrized(components, axes):
        return sum(components[order] for order in permutations(axes)) / factorial(len(axes))

    for channel, derivative_order in DISTINCT_DERIVATIVE_ORDERS.items():
        if channel not in blocks:
            continue
        components = blocks[channel]
        # The axis tuple has one gamma index followed by the derivative indices.
        index_count = 1 + derivative_order
        result[channel] = [symmetrized(components, axes)
                           for axes in combinations(DIRECTIONS, index_count)]

    for channel, (distinct_input, partial_input) in PARTIALLY_DIAGONAL_INPUTS.items():
        if distinct_input not in blocks or partial_input not in blocks:
            continue
        components = blocks[distinct_input] | blocks[partial_input]
        result[channel] = [
            symmetrized(components, (i, i, k, l)) - symmetrized(components, (j, j, k, l))
            for (i, j), (k, l) in COMPLEMENTS.items()
        ]
    return {name: np.stack(values, axis=1) for name, values in result.items()}


def local_projectors(channel, family, k):
    g = gamma
    k2 = k @ k
    slash = np.einsum("i,ijk->jk", k, g)
    nonzero = k != 0
    n = np.count_nonzero(nonzero)
    tensor = channel in ("t", "tp")
    if not tensor:
        if family == 2:
            result = (g - k[:, None, None] * slash / k2) / 3
        else:
            if n < 2:
                raise FloatingPointError("too few nonzero momentum components")
            result = np.zeros_like(g)
            active = k[nonzero, None, None]
            if family == 3:
                result[nonzero] = (g[nonzero] - slash / (n * active)) / (n - 1)
            else:
                inverse_slash = (g[nonzero] / active).sum(axis=0)
                result[nonzero] = (g[nonzero] - 2 * slash / (n * active)
                                   + active * inverse_slash / n) / (n - 1)
    else:
        i, j = np.array(PAIRS).T
        base = sigma[j, i]
        ki, kj = k[i, None, None], k[j, None, None]
        transverse = ki * g[j] - kj * g[i]
        if family == 2:
            result = (base + slash @ transverse / k2) / 3
        else:
            if n < 3:
                raise FloatingPointError("too few nonzero momentum components")
            active = nonzero[i] & nonzero[j]
            weight = 1 if family == 3 else 2
            result = np.zeros_like(base)
            result[active] = base[active] - weight * (g[j[active]] @ slash / ki[active]
                                                       - g[i[active]] @ slash / kj[active]) / n
            if family == 4:
                reciprocal = k[nonzero, None, None]
                inverse_slash = (g[nonzero] / reciprocal).sum(axis=0)
                result[active] += transverse[active] @ inverse_slash / n
            result *= 2 / ((n - 1) * (n - 2))
        result = 1j * result  # Native tensor insertion is -i sigma.
    return result @ gamma5 if channel in ("a", "tp") else result


def tree_level_projector(born):
    """Normalize each adjoint so its spin trace with the free vertex is 4 / n."""
    adjoint = born.conj().swapaxes(-1, -2)
    spin_norm = np.sum(np.abs(born)**2, axis=(-2, -1)) / 4
    return adjoint / (len(born) * spin_norm[:, None, None])


def one_derivative_projectors(channel, _family, k):
    g = gamma
    slash = np.einsum("i,ijk->jk", k, g)
    if channel in ("vDd", "aDd"):
        result = -1j * g / (3 * k[:, None, None])
    elif channel in ("vDnd", "aDnd"):
        result = np.array([-1j * (2 * (g[i] * k[i] + g[j] * k[j]) - slash) / (6 * k[i] * k[j])
                           for i, j in PAIRS])
    elif channel.endswith("Dd"):
        inverse_sigma_k = [sum(sigma[j, l] / k[l] for l in DIRECTIONS if l != j)
                           for j in DIRECTIONS]
        result = np.array([(sigma[j, i] - inverse_sigma_k[j] * k[i] / 4) / (6 * k[j])
                           for i in DIRECTIONS for j in DIRECTIONS if i != j])
    else:
        sigma_k = np.einsum("i,ijab->jab", k, sigma)
        matrices = []
        for i in DIRECTIONS:
            for j, l in PAIRS:
                if i in (j, l):
                    continue
                trace = (sigma_k[i] / (k[j] * k[l])
                         - (sigma_k[j] / (k[i] * k[l]) + sigma_k[l] / (k[i] * k[j])) / 2)
                matrices.append((sigma[j, i] / k[l] + sigma[l, i] / k[j] - trace / 2) / 3)
        result = np.array(matrices)
    return result @ gamma5 if channel.startswith(("a", "tp")) else result


def higher_derivative_projectors(channel, _family, k):
    slash = np.einsum("i,ijk->jk", k, gamma)
    if DISTINCT_DERIVATIVE_ORDERS[channel] == 2:
        result = np.array([(3 * slash - 4 * sum(gamma[i] * k[i] for i in axes))
                           / (4 * np.prod(k[list(axes)])) for axes in combinations(DIRECTIONS, 3)])
    else:
        k2 = k @ k
        inverse_slash = np.einsum("i,ijk->jk", 1 / k, gamma)
        norm = (k2 * np.sum(1 / k**2) / 16 - 1) * np.prod(k)
        if abs(norm) < 1e-14:
            raise FloatingPointError("degenerate three-derivative momentum")
        result = (1j * (k2 * inverse_slash / 4 - slash) / norm)[None, ...]
    return result @ gamma5 if channel in ("aDD", "aDDD") else result


def partially_diagonal_projectors(channel, family, k):
    g = gamma
    k2 = k @ k
    slash = np.einsum("i,ijk->jk", k, g)
    result = []
    used = 0
    for (i, j), (l, m) in COMPLEMENTS.items():
        delta = k[i]**2 - k[j]**2
        delta_other = k[l]**2 - k[m]**2
        prod = k[l] * k[m]
        if family == 2:
            matrix = 1j / 6 * (g[i] / k[i] - g[j] / k[j]) / prod
        elif abs(delta) < 1e-14 or (family == 5 and abs(delta_other) < 1e-14):
            matrix = np.zeros((4, 4), complex)
        else:
            used += 1
            if family == 3:
                numerator = slash
            elif family == 4:
                numerator = slash - k2 / 2 * (g[i] / k[i] + g[j] / k[j])
            else:
                norm_difference = k[i]**2 + k[j]**2 - k[l]**2 - k[m]**2 - 1
                numerator = ((g[i] / k[i] - g[j] / k[j]) * delta
                             + 2 * (g[l] * k[l] + g[m] * k[m])
                             + k2 / 2 * (g[i] / k[i] + g[j] / k[j]) * norm_difference)
                numerator -= 2 * (g[l] / k[l] - g[m] / k[m]) / (1/k[l]**2 - 1/k[m]**2)
                numerator /= 2
            matrix = 1j * numerator / (delta * prod)
        result.append(matrix)
    result = np.asarray(result)
    if family >= 3:
        if not used:
            raise FloatingPointError("no usable partially diagonal components")
        result /= used
    return result @ gamma5 if channel == "aDDD2" else result


# Family 1 uses the shared tree-level projector. Other families use these formulas.
ALTERNATIVE_PROJECTORS = {
    **dict.fromkeys(("v", "a", "t", "tp"), local_projectors),
    **dict.fromkeys(("vDd", "vDnd", "aDd", "aDnd", "tDd", "tDnd", "tpDd", "tpDnd"),
                    one_derivative_projectors),
    **dict.fromkeys(DISTINCT_DERIVATIVE_ORDERS, higher_derivative_projectors),
    **dict.fromkeys(PARTIALLY_DIAGONAL_INPUTS, partially_diagonal_projectors),
}


def inventory(paths):
    """Group configurations by momentum and check the common lattice shape."""
    momenta = defaultdict(dict)
    lattice_shape = None
    for path in paths:
        with h5py.File(path, "r") as file:
            if "lattice_shape" not in file:
                raise ValueError(f"{path}: missing lattice_shape. Regenerate this file with Zfac.py.")
            shape = tuple(file["lattice_shape"][()])
            if lattice_shape is not None and shape != lattice_shape:
                raise ValueError(f"{path}: lattice shape differs from the earlier inputs")
            lattice_shape = shape
            for tag in file["data"]:
                match = SAMPLE_TAG.fullmatch(tag)
                if match is None:
                    raise ValueError(f"{path}: unexpected /data/{tag}")
                *modes, configuration = match.groups()
                momentum = tuple(map(int, modes))
                if configuration in momenta[momentum]:
                    raise ValueError(f"Duplicate configuration {configuration} at momentum {momentum}")
                momenta[momentum][configuration] = (path, tag)
    if not momenta:
        raise ValueError("No configurations found in the inputs")
    return lattice_shape, momenta


def read_ensemble(sources):
    """Stack the propagators and vertices with configuration as the first axis."""
    propagators, vertices = [], defaultdict(list)
    for path, tag in sources:
        with h5py.File(path, "r") as file:
            sample = file[f"data/{tag}"]
            prop = sample["propagator"]
            propagators.append([prop["minus"][()], prop["plus"][()]])
            channels = sample["vertices"]
            if vertices and channels.keys() != vertices.keys():
                raise ValueError(f"{path}: /data/{tag} has different vertex channels")
            for name, dataset in channels.items():
                vertices[name].append(dataset[()])
    return np.stack(propagators), {name: np.stack(values) for name, values in vertices.items()}


# Adapted from jackknife and jackme in GLWC3 project2/10_RCs/util.py.
def jackknife(dat, d: int | None = 1, *, fullQ: bool = False):
    """Leave out one bin of size d at a time. fullQ prepends the full mean."""
    if d is None:
        return dat.mean(axis=0, keepdims=True)  # Full sample only.

    dat_run = dat if d == 1 else dat.reshape(-1, d, *dat.shape[1:]).mean(axis=1)
    n = len(dat_run)
    dat_jk = np.array([np.mean(np.delete(dat_run, i, axis=0), axis=0) for i in range(n)])
    if fullQ:
        return np.concatenate((dat.mean(axis=0, keepdims=True), dat_jk))
    return dat_jk


def jackme(dat_jk, *, fullQ: bool = False):
    """Return the central estimate and error. With fullQ, row 0 is the estimate."""
    if fullQ:
        dat_mean, dat_jk = dat_jk[0], dat_jk[1:]
        if len(dat_jk) == 0:
            return dat_mean, None
    else:
        dat_mean = np.mean(dat_jk, axis=0)

    n = len(dat_jk)
    dat_err = np.sqrt(np.var(dat_jk, axis=0, ddof=0) * (n - 1))
    return dat_mean, dat_err


def projector_choice(value):
    channel, _, number = value.partition("=")
    if channel not in MAX_FAMILY or not number.isdecimal():
        raise argparse.ArgumentTypeError("Specify a known channel and family, for example v=2")
    family = int(number)
    if not 1 <= family <= MAX_FAMILY[channel]:
        raise argparse.ArgumentTypeError(f"{channel} supports families 1 through {MAX_FAMILY[channel]}")
    return channel, family


def write_results(group, results, families):
    for channel, quantities in results.items():
        output = group.create_group(channel)
        output.create_dataset("projector", data=families[channel])
        for name, dat_jk in quantities.items():
            mean, err = jackme(dat_jk, fullQ=True)
            output.create_dataset(name, data=mean)
            if err is not None:
                output.create_dataset(name + "_jackknife", data=dat_jk[1:])
                output.create_dataset(name + "_error", data=err)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", type=Path, help="HDF5 files from Zfac.py")
    parser.add_argument("--output", required=True, type=Path, help="New HDF5 file for the RI/MOM results")
    parser.add_argument("--projector", action="append", type=projector_choice, default=[], metavar="CHANNEL=FAMILY",
                        help="Override a projector choice. Repeat for each channel.")
    listing = "\n".join(f"{name:7} 1-{limit} (default {PROJECTORS[name]})"
                        for name, limit in MAX_FAMILY.items())
    parser.add_argument("--list-projectors", action="version", version=listing,
                        help="Show the available projector families")
    parser.add_argument("--bin-size", type=int, default=1, help="Configurations per jackknife bin")
    parser.add_argument("--no-jackknife", action="store_true", help="Compute only the full-sample result")
    args = parser.parse_args()
    if args.bin_size < 1:
        parser.error("--bin-size must be positive")
    families = PROJECTORS | dict(args.projector)

    lattice_shape, momenta = inventory(args.inputs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.output, "x") as output:
        output.create_dataset("lattice_shape", data=lattice_shape)
        for momentum, sources in sorted(momenta.items()):
            configurations = sorted(sources, key=int)
            ids = np.array(configurations, dtype=h5py.string_dtype())
            count = len(configurations)
            bin_size = args.bin_size if count > 1 and not args.no_jackknife else None
            if count == 1 and not args.no_jackknife:
                print(f"Momentum {momentum}: one configuration, full-sample estimate only")
            if bin_size is not None and (count % bin_size or count < 2 * bin_size):
                raise ValueError(f"Momentum {momentum}: {count} configurations cannot form at least two "
                                 f"equal bins of size {bin_size}")

            # Average over configurations for the full sample and the same omitted bins.
            propagators, raw_vertices = read_ensemble([sources[cfg] for cfg in configurations])
            propagators_jk = jackknife(propagators, d=bin_size, fullQ=True)
            vertices_jk = {name: jackknife(dat, d=bin_size, fullQ=True)
                           for name, dat in raw_vertices.items()}

            # Amputate and project each sample at the same lattice momentum.
            # The half-unit time shift matches the antiperiodic convention in Zfac.cpp.
            k = np.sin(2 * np.pi * (np.array(momentum) + [0, 0, 0, 0.5]) / lattice_shape)
            results = ri_mom(propagators_jk, vertices_jk, k, families)

            # Store the full-sample result, replicas and errors.
            nx, ny, nz, nt = momentum
            group = output.create_group(f"ri_mom/px{nx}py{ny}pz{nz}pt{nt}")
            group.create_dataset("k_xyzt", data=k)
            group.create_dataset("configurations", data=ids)
            if bin_size is not None:
                group.create_dataset("omitted_configurations", data=ids.reshape(-1, bin_size))
            write_results(group, results, families)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
