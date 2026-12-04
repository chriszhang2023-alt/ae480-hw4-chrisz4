"""Export one BLAST stagnation solution as CSV and print its wall fluxes."""

import argparse
import csv
from pathlib import Path

import h5py


def decode(value):
    """Return HDF5 text as str. Byte strings must contain valid UTF-8."""
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def export_profiles(archive, output):
    """Read a completed single-station archive and create a new CSV.

    archive and output are paths. The archive must contain dimensional
    stagnation-point results. Return the wall heat and species fluxes.
    Raise OSError for file errors, KeyError for missing data, or ValueError
    for incompatible metadata or profile dimensions.
    """
    with h5py.File(archive, "r") as solution:
        if (
            decode(solution.attrs.get("schema", "")) != "BLAST.BLOutputs"
            or decode(solution.attrs.get("complete", "")) != "true"
        ):
            raise ValueError("Expected a completed BLAST HDF5 archive.")
        if solution["x"][:].tolist() != [0.0]:
            raise ValueError("Expected a single stagnation station at x = 0.")
        station = solution["stations/000000"]
        fluxes = station["fluxes/dimensional"]
        if decode(fluxes.attrs.get("present", "")) != "true":
            raise ValueError("Dimensional wall fluxes are unavailable.")

        species = [decode(name) for name in solution["meta/species_names"][:]]
        y = station["kinematics/y"][:]
        temperature = station["T"][:]
        velocity_ratio = station["fields/F"][:]
        mass_fractions = station["fields/Y"][:]
        components = ("total", "conduction", "diffusion", "tdr")
        heat = {name: float(fluxes[f"heat/{name}"][0]) for name in components}
        species_fluxes = dict(zip(species, fluxes["J"][:, 0], strict=True))

    if (
        y.ndim != 1 or y.size < 2 or y[0] != 0.0
        or temperature.shape != y.shape or velocity_ratio.shape != y.shape
        or mass_fractions.shape != (len(species), y.size)
    ):
        raise ValueError("The archive contains inconsistent profile dimensions.")

    with output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["y_m", "T_K", "F", *(f"Y_{name}" for name in species)])
        writer.writerows(zip(y, temperature, velocity_ratio, *mass_fractions, strict=True))
    return heat, species_fluxes


def main():
    """Parse CLI arguments, export profiles, and print signed wall fluxes.

    Exit with a command-line error if the input is invalid or the output
    already exists. The default CSV path is next to the input archive.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="BLAST solution (.h5 or .hdf5)")
    parser.add_argument("-o", "--output", type=Path, help="New CSV path")
    args = parser.parse_args()
    output = args.output or args.archive.with_name(f"{args.archive.stem}_profiles.csv")
    try:
        heat, species_fluxes = export_profiles(args.archive, output)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))

    print(f"Profiles saved to {output}")
    print("\nWall heat flux [W/m^2], positive toward the wall")
    for component, value in heat.items():
        print(f"  {component:<10} {value: .8e}")
    print("\nWall diffusive mass flux [kg/(m^2 s)], positive into the gas")
    for species, value in species_fluxes.items():
        print(f"  {species:<10} {value: .8e}")
    print(f"  {'sum':<10} {sum(species_fluxes.values()): .8e}")


if __name__ == "__main__":
    main()

