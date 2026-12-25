#!/usr/bin/env python3
"""Check / document external public synchrotron datasets used by JAXspec benchmarks.

Usage:
    python benchmarks/fetch_data.py           # Check local presence of all datasets
    python benchmarks/fetch_data.py --info    # Print download DOIs and expected paths
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATASETS = [
    {
        "name": "Sb/Ag(111) (Cruguel 1997)",
        "path": ROOT / "benchmarks" / "data" / "sbag111_sb4d_azimuthal_cruguel1997.txt",
        "source": "Bundled in repo (MsSpec Spectroscopy Masterclass, IPR Rennes)",
        "license": "Academic reference",
    },
    {
        "name": "BLG/SiC(0001) (Razado-Colambo 2018)",
        "path": ROOT / "benchmarks" / "data" / "blg_sic",
        "source": "Sci. Rep. 8, 10190 (2018), doi:10.1038/s41598-018-28402-0",
        "license": "CC BY 4.0",
    },
    {
        "name": "Sn/Au(111) 0039.ms (Hochhaus 2025)",
        "path": ROOT / ".cache" / "snau111_best" / "best" / "0039.ms",
        "source": "TUDOdata doi:10.17877/TUDODATA-2026-3D1ERC (not redistributed in Git)",
        "license": "CC BY 4.0",
    },
    {
        "name": "Diamond(111) (Tomita 2026)",
        "path": ROOT / "benchmarks" / "data" / "bdiamond" / "fig2c_exp.npy",
        "source": "Nat. Commun. 17, 3482 (2026), doi:10.1038/s41467-026-70231-7 (download MOESM4_ESM.xlsx locally; not redistributed)",
        "license": "CC BY-NC-ND 4.0",
    },
    {
        "name": "Ni-doped Fe3O4(001) (Taskin 2023)",
        "path": ROOT / "benchmarks" / "data" / "nife3o4" / "extracted" / "Fig3c.txt",
        "source": "Zenodo doi:10.5281/zenodo.8278025 (extract into benchmarks/data/nife3o4/extracted/)",
        "license": "CC BY 4.0",
    },
    {
        "name": "h-BN/Ni(111) 2D PhD (PSI PEARL)",
        "path": ROOT / "benchmarks" / "data" / "hbnni" / "export" / "hbnni-phd-exp-2d-modf.etpai",
        "source": "PSI PEARL pmsco-public (https://gitea.psi.ch/pearl-public/pmsco-public)",
        "license": "Open academic example",
    },
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--info", action="store_true", help="Print full provenance details")
    args = parser.parse_args()
    missing = 0
    print("=== JAXspec External Dataset Status ===")
    for ds in DATASETS:
        ok = ds["path"].exists()
        status = "OK     " if ok else "MISSING"
        if not ok:
            missing += 1
        print(f"  [{status}] {ds['name']}")
        if args.info or not ok:
            print(f"            expected: {ds['path']}")
            print(f"            source:   {ds['source']} ({ds['license']})")
    if missing:
        print(f"\n{missing} dataset(s) missing locally. Download from the DOIs above (no silent fallback).")


if __name__ == "__main__":
    main()
