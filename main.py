import numpy as np
from ase.build import bulk
from ase.io import write
from scipy.special import sph_harm_y
from scipy.constants import physical_constants

ke = 14.399645  # eV Angstrom

physical_constants["Boltzmann constant in eV/K"]

charges = {
    "Ga": +3.0,
    "As": -3.0,
}
rcut = 30.0


def make_host(nvac=0, supercell: tuple[int, int, int] = (3, 3, 3), a=5.653):

    atoms = bulk(
        "GaAs",
        crystalstructure="zincblende",
        a=a,
        cubic=True,
    ).repeat(supercell)

    atoms.pbc = False

    # Find Ga atom closest to the supercell center
    center = atoms.cell.sum(axis=0) / 2
    ga = np.where(atoms.numbers == 31)[0]

    idx = ga[np.argmin(np.linalg.norm(atoms.positions[ga] - center, axis=1))]

    # Center the substitutional site at the origin
    atoms.translate(-atoms.positions[idx])

    # Identify nearest-neighbor As atoms
    r = np.linalg.norm(atoms.positions, axis=1)
    nn = np.where((atoms.numbers == 33) & np.isclose(r, a * np.sqrt(3) / 4))[0]

    assert len(nn) == 4

    # Remove central Ga and selected As neighbors
    del atoms[[idx, *nn[:nvac]]]

    # Apply spherical cutoff
    r = np.linalg.norm(atoms.positions, axis=1)
    atoms = atoms[r <= rcut + 1e-8]

    return atoms


def unit(v):
    return v / np.linalg.norm(v)


def local_axes(atoms, a=5.653):
    r = np.linalg.norm(atoms.positions, axis=1)

    nn = atoms.positions[(atoms.numbers == 33) & np.isclose(r, a * np.sqrt(3) / 4)]

    match len(nn):
        case 4:  # Td
            return np.eye(3)

        case 3:  # C3v
            z = -unit(nn.sum(axis=0))

        case 2:  # C2v
            z = unit(nn.sum(axis=0))

        case _:
            raise ValueError("Unexpected coordination")

    x = unit(nn[0] - np.dot(nn[0], z) * z)
    y = np.cross(z, x)

    return np.array([x, y, z])


def crystal_field(atoms, ranks=(2, 4, 6)):
    pos = atoms.positions @ local_axes(atoms).T

    Z = np.array([charges[s] for s in atoms.get_chemical_symbols()])

    r = np.linalg.norm(pos, axis=1)
    theta = np.arccos(np.clip(pos[:, 2] / r, -1, 1))
    phi = np.arctan2(pos[:, 1], pos[:, 0])

    A = {}

    for k in ranks:
        for q in range(-k, k + 1):
            C = np.sqrt(4 * np.pi / (2 * k + 1)) * sph_harm_y(k, q, theta, phi)

            A[k, q] = -ke * np.sum(Z * C.conj() / r ** (k + 1))

    return A


def run():
    for nvac, sym in enumerate(["Td", "C3v", "C2v"]):
        atoms = make_host(nvac=nvac)
        A = crystal_field(atoms)

        write(f"{sym}.xyz", atoms)

        print(f"\n{sym}: {len(atoms)} point charges")

        for (k, q), val in A.items():
            if q >= 0 and abs(val) > 1e-10:
                print(f"A({k},{q}) = {val.real:+.8e}")


def main() -> None:
    print("eloo theere")
