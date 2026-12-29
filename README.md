# Auditing a released chest CT generator for patient copying

Code, dated plans, patient lists, and results for the manuscript "Auditing a released chest CT generator for patient copying: a lung vessel fingerprint with a positive control".

- `src/`: analysis code. `fingerprint.py` (vessel fingerprint), `gen_batch.py` (synthetic volumes), `analyze.py` (main audit), `pc_*.py` (positive control, released masks, whole-image tests), `param_a5.py` (robustness), `rd_analyze.py` (physician reading), `a6_run.py` and `a6_analyze.py` (denoising-error test), `fig*.py` (figures). Paths at the top of each file must be adapted.
- `plans/`: the dated amendments (in Vietnamese) and the checksums stored when each was fixed.
- `results/`: result files behind every table, with public patient identifiers of LIDC-IDRI and the Navarra cohort.

Data and weights are not included. LIDC-IDRI: doi 10.7937/K9/TCIA.2015.LO9QL9SX. Navarra cohort: doi 10.5281/zenodo.21894313. MAISI and VISTA3D weights: from their developers, under their licenses.

Research use only. This is not a privacy guarantee for any model.
