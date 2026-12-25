TITLE:
Dataset corresponding to the paper "Structural analysis of Sn on Au(111) at low coverages: Towards the Au2Sn surface alloy with alternating fcc and hcp domains"

AUTHORS:
Hochhaus, Julian Andreas, TU Dortmund University
Hilgers, Stefanie, TU Dortmund University
Schmitz, Marie, TU Dortmund University
Kesper, Lukas, TU Dortmund University
Berges, Ulf, TU Dortmund University
Westphal, Carsten, TU Dortmund University

CONTACT:
julian.hochhaus@tu-dortmund.de

DATASET DOI:
https://doi.org/10.17877/TUDODATA-2026-3D1ERC

DATASET CITATION:
Hochhaus, Julian Andreas; Hilgers, Stefanie; Schmitz, Marie; Kesper, Lukas; Berges, Ulf; Westphal, Carsten, 2026, "Dataset corresponding to the paper "Structural analysis of Sn on Au(111) at low coverages: Towards the Au2Sn surface alloy with alternating fcc and hcp domains",  https://doi.org/10.17877/TUDODATA-2026-3D1ERC, TUDOdata

RELATED PUBLICATION:
Is Supplement To: 
Hochhaus, J.A., Hilgers, S., Schmitz, M. et al. Structural analysis of Sn on Au(111) at low coverages: Towards the Au2Sn surface alloy with alternating fcc and hcp domains. Sci Rep 15, 7953 (2025). 
DOI: 10.1038/s41598-025-91733-2
https://doi.org/10.1038/s41598-025-91733-2

ABSTRACT OF PUBLICATION:

We report on the structural and chemical evolution of submonolayer Sn on Au(111) up to the formation of the striped Au2Sn surface alloy. Using Low-Energy Electron Diffraction (LEED) and Scanning Tunneling Microscopy (STM), we identify a previously unobserved hexagonal (2×2)-reconstruction at a Sn film thickness of ≈0.28 monolayers (ML). X-ray Photoelectron Spectroscopy (XPS) analysis reveals that the (2×2)-structure is not chemically bonded to the Au(111) substrate. With increasing Sn coverage, the (2×2)-reconstruction performs a structural transition into a mixed phase before forming a local (√3×√3)R30°-reconstruction at a Sn film thickness of 0.33ML. This reconstruction is superimposed by a larger periodicity resembling the herringbone reconstruction of clean Au(111). Our XPS analysis identifies this phase as an Au2Sn-alloy. By combining high-resolution x-ray photoelectron diffraction (XPD) measurements of Au4f and Sn4d 4d core levels with simulations based on a genetic algorithm, we propose a structural model for the Au2Sn-supercell, revealing an unusually large unit cell with Rec(26×√3)-periodicity. This study advances the understanding of the structural evolution of Sn surface reconstructions on Au(111) up to the formation of the Au2Sn surface alloy. Furthermore, it provides insights into the structural arrangements emerging at higher submonolayer Sn coverages on Au(111), offering potential pathways towards realizing freestanding stanene.


DATASET DESCRIPTION:

Analysis XPD Data:

* .txt files contain the measured data, with column 1 containing the kinetic energies and the other columns containing the measured counts in the 9 different CEM's.
* .xml files contain spectrometers metadata.
* Datasets were recorded over several days, therefore, the full XPD pattern is created from the multiple datasets recorded on different days.
* Simulated XPD spectra were calculated using the EDAC algorithm. Details can be found in the following paper: https://doi.org/10.1103/PhysRevB.63.075404
* The structural optimization was conducted using a genetic optimization algorithm. Further details on the XPD structural optimization are given in the 'Methods' section of the corresponding paper.

Analysis XPS Data:

* .txt files contain the measured data, with column 1 containing the kinetic energies and the other columns containing the measured counts in the 9 different CEM's.
* .csv files contain the summed data, with column 1 containing the kinetic energies and the second column containing the summed intensity of the 9 CEM's.
* .xml files contain spectrometers metadata.
* Data was analyzed using LG4X-V2: https://zenodo.org/records/15223359

Analysis LEED Data:

LEED patterns were simulated using LEEDPat: 
https://www.fhi.mpg.de/958975/LEEDpat4

Analysis STM Data:

Gwyddion was used for STM data analysis: 
https://gwyddion.net/

Structural Model:

* The structural models were generated using the Python ASE package: https://ase-lib.org/index.html
* The structural model was visualized using VESTA: https://jp-minerals.org/vesta/en/




LICENSE:
This work is licensed under Creative Commons Attribution 4.0 International (CC-BY 4.0). To view a copy of this license, visit https://creativecommons.org/licenses/by/4.0/

This license requires that reusers give credit to the creator. It allows reusers to distribute, remix, adapt, and build upon the material in any medium or format, even for commercial purposes.
