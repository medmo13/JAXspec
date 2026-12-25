# Experimental data used in benchmarks/

Downloaded 2026-10-15 from the MsSpec Spectroscopy Masterclass (IPR Rennes, D. Sébilleau / S. Tricot),
https://git.ipr.univ-rennes.fr/stricot/MsSpecSpectroscopyMasterclass (commit 508e2c35), as plain data
(the activity scripts were read, not run).

| file | origin in the repository | experiment |
|---|---|---|
| cofe001_c1s_polar_100_saiki1989.txt | Activity09/experimental_data.txt | C 1s / O 1s intensity ratio, polar scan along the [100] azimuth, alpha3 CO on Fe(001), Al K-alpha, E_kin = 1202 eV. R. S. Saiki, G. S. Herman, M. Yamada, J. Osterwalder, C. S. Fadley, Phys. Rev. Lett. 63, 283 (1989). Polar angle from the surface normal (the paper plots it from the surface). |
| sbag111_sb4d_azimuthal_cruguel1997.txt | Activity02/data.txt | Sb 4d azimuthal scan at 40 deg polar (external), h nu = 80 eV (E_kin about 45 eV), Sb on Ag(111) after 10 ML Ag, averaged and C3v-symmetrised by the authors, normalised to [0, 1] in the masterclass. H. Cruguel et al., Phys. Rev. B 55, R16061 (1997). |

Reported findings used for comparison:
- Saiki 1989: CO tilted 55 +- 2 deg from the normal along <100> azimuths, probably fourfold hollow; C height above
  the Fe plane in two ranges 0.22 +- 0.10 and 0.63 +- 0.10 Angstrom (from the weak [110] azimuthal feature, not from
  the polar scan); experimental anisotropy about a factor 2 below single-scattering theory (vibrations and C in other
  states); four <100> domains equally populated; SSC with CO + 5 Fe atoms.
- Cruguel 1997: surface substitutional site (c) best (R = 0.02 at 80 eV) against fcc adatom (a, R = 0.05) and
  second-layer substitution (b, R = 0.05); fitted parameters: kinetic energy inside the crystal / inner potential and
  internal polar angle (32 deg internal for 40 deg external at 90 eV); full MS, 13 Angstrom cluster, Hedin-Lundqvist
  potential; Sb-Sb environments refine the agreement further.

## Additional external public datasets (cached under `.cache/`, gitignored)

| dataset | source / DOI | license | used in |
|---|---|---|---|
| `BLG/SiC(0001)` C 1s (326.1 eV) | I. Razado-Colambo et al., *Sci. Rep.* **8**, 10190 (2018), doi:`10.1038/s41598-018-28402-0` | CC BY 4.0 | `bench_e_real2_blg_ad.py` |
| `Sn/Au(111)` Sn 4d (211.7 eV, `0039.ms` structure + `.xpd`) | J. A. Hochhaus et al., *Sci. Rep.* **15**, 7953 (2025), doi:`10.1038/s41598-025-91733-2`; TUDOdata doi:`10.17877/TUDODATA-2026-3D1ERC` (`best/0039.ms` cached locally at `.cache/snau111_best/best/0039.ms`, NOT redistributed in Git) | CC BY 4.0 | `bench_e_real3_snau111.py`, `bench_e_highp_snau111_buckling.py` |
| Boron-doped `Diamond(111)` C 1s (610 eV) | H. Tomita et al., *Nat. Commun.* **17**, 3482 (2026), doi:`10.1038/s41467-026-70231-7` (`MOESM4_ESM.xlsx`, not redistributed in Git) | CC BY-NC-ND 4.0 | `bench_e_real4_bdiamond_ad.py` |
| Ni-doped `Fe3O4(001)` Ni L3M45M45 (840 eV, `Fig3c-e.txt`) | M. Taskin et al., *Phys. Rev. B* **108**, 155403 (2023), doi:`10.1103/PhysRevB.108.155403`; Zenodo `8278025` | CC BY 4.0 | `bench_e_real5_nife3o4_ad.py`, `bench_e_highp_fe3o4_tomography.py` |
| `h-BN/Ni(111)` N 1s 2D PhD (84–396 eV) | PSI PEARL `pmsco-public` example data (`https://gitea.psi.ch/pearl-public/pmsco-public`) | Open academic example | `bench_e_real6_hbnni_phd2d_ad.py` |
