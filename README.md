RELION 5.1.1 - FAST BRANCH optimised for MSKCC Iris cluster
============

RELION (for REgularised LIkelihood OptimisatioN) is a stand-alone computer
program for Maximum A Posteriori refinement of (multiple) 3D reconstructions
or 2D class averages in cryo-electron microscopy. It is developed in the
research group of Sjors Scheres at the MRC Laboratory of Molecular Biology.

If RELION is useful in your work, please cite our papers.

Comprehensive documentation of RELION and tutorials are stored [here](https://relion.readthedocs.io/).

## Optimisations

All code acceleration and features were added by Claude Opus 5.5 in xhigh-effort mode.

Most accelerations were implemented as separate binaries, e.g. `relion_refine_fast` has the optimisations, `relion_refine` should be identical to standard RELION. The GUI has an option in the Compute tab `Use fast refine binary?` to use the optimised binaries, this is on by default if the supplied environment config is used.

Support for SLURM arrays was added. The original RELION expected multiple node parallelisations through MPI workers, this doesn't work on the Iris cluster (and also didn't work on the MIT cluster). Now, jobs that are parallel across micrographs, for example motion correction, CTF estimation, auto-picking, particle extraction, Bayesian polishing, can all be submitted as SLURM arrays (set in the 'Running') tab. This allows for easy gains. A nice example is particle extraction, which can use the (usually vacant) CPU nodes and extract all particles in 2 mins, compared to 2hrs for an equivalent cryoSPARC job on Iris.

There are also some quality of life features added.
- **Cryosparc job import.** Found as a new tab in `Import`, this replicates the functionallity of the `pyem` script `csparc2star.py` but helps with job tracking and ease of use. It also implements an optional Automatic Y-axis flipping detector, to see if particle coordinates need flipping to match the RELION motion-corrected micrographs. The shifts between RELION motion-correction and cryoSPARC motion-correction can also be measured, allowing adjustment of particle coordinates. Claude also decided to add a function where particle alignments would be adjusted, in theory allowing for direct reconstructions without local re-refinement, but this is a bit untested and I'd probably still recommend the usual process of local re-refinement in RELION (and RELION CTF refinement).
- **Job plotting.** For 3D classification and refinement job types, the `Job actions` menu has a `Plot` button, it'll show per-iteration resolution (for refinements) or class occupancy (for 3D classification).
- **Per-job running defaults.** Based on some rough benchmarks, sensible values for MPI, threads, memory have been saved and are already set for each job type. The help text will show some additional details. This saves the user from having to remember that, say, particle extraction uses a very different MPI count to 3D refinement.
- **Automatic SLURM partition selection.** Jobs will be submitted to the cpu, cpushort, gpu, gpushort partitions automatically depending on resource requirement.

We are using this RELION version extensively without too many problems so far. **Please report issues if you have them.** It's pretty easy to fix these, provided I haven't run out of weekly Claude usage.


## Installation

See our [installation instructions](https://relion.readthedocs.io/en/release-5.1/Installation.html).

MSKCC-specific instructions are in [README_MSKCC.md](README_MSKCC.md)

You will have to set up a Python environment to use Python modules (e.g. Blush, ModelAngelo and DynaMight).
Thus, please read the above instructions carefully even if you are familiar with earlier versions.

## Class Ranker

The default model for the class ranker has been trained and tested in Python 3.9.12 with Pytorch 1.10.0 and Numpy 1.20.0.
If you wish to retrain the class ranker model with your own data, please refer to [this repo](https://github.com/3dem/relion-classranker).
