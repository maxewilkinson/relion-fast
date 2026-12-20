# relion_refine_fast and relion_run_motioncorr_fast

This branch adds two sets of optimised binaries; the standard binaries are not changed.

* `relion_refine_fast(_mpi)`: 3D auto-refine, 3D classification and 2D classification (EM and VDAM).
* `relion_run_motioncorr_fast(_mpi)`: RELION's own motion correction on the GPU (see
  [relion_run_motioncorr_fast](#relion_run_motioncorr_fast)), with SLURM arrays over several nodes.

It also adds GUI defaults per job type and one SLURM template for all jobs (see
[Cluster set-up](#cluster-set-up-gui-defaults-and-slurm-submission)).

The Import job can also import particles from cryoSPARC (see
[Importing cryoSPARC particles](#importing-cryosparc-particles-import-job-relion_import---do_cryosparc)).

`relion_refine_fast` and `relion_refine_fast_mpi` are drop-in replacements for `relion_refine` and
`relion_refine_mpi`. They take the same command-line arguments, read and write the same files, and
implement the same algorithm. The GPU expectation step has been redesigned around batched matrix
multiplications, and the reconstruction (M-step) runs on the GPU. The standard binaries are not
changed: all new code is only reachable when the `fast` binaries run.

Iterations or options that the fast code does not handle fall back to the standard RELION code
automatically, one iteration at a time.

## Using it

* Command line: replace `relion_refine_mpi` by `relion_refine_fast_mpi` (or `relion_refine` by
  `relion_refine_fast`). Nothing else changes.
* GUI: *3D auto-refine*, *3D classification* and *2D classification* have a new option on the Compute tab,
  **Use fast refine binary?** Its default can be set with the environment variable
  `RELION_USE_FAST_REFINE=true`.
* Each iteration, rank 1 prints one line saying whether the fast path is used, and one line
  with wall times:

  ```
  relion_refine_fast: iteration 7 uses the batched GPU expectation step
  relion_refine_fast: iteration 7 wall times (rank 1): expectation= ... s, combine+symmetrise= ... s, maximization= ... s, FSC/write/other= ... s
  ```

## What is different inside

Expectation step (per batch of 2048 particles per MPI rank):

1. **Image preparation** (`fastBatchedPrep`). Integer translation, norm correction, soft
   masking, centring, FFT, windowing and power spectra are done for a whole chunk of particles at
   once with a batched cuFFT, instead of dozens of small CUDA calls per particle. CTFs are still
   computed on the CPU with RELION's own code.
2. **Coarse pass**. Each iteration, all coarse reference projections are computed once (texture
   interpolation identical to RELION). For a batch, the squared differences of all particles
   against all orientations and translations are then two TF32 GEMMs. Significance thresholding
   (the cumulative-weight cut at `adaptive_fraction`) is exact: a 3-pass radix select replaces
   RELION's sort.
3. **Fine pass and weighted sums**, using one of two routes per particle:
   * *Dense route* (broad posteriors). The fine pass is a GEMM against a bank of fine
     projections. Weighted images are accumulated per orientation across all particles ("slice
     bank") and backprojected once at the end of the iteration.
   * *Subset route* (peaked posteriors, and all local searches). Each particle gets its own list
     of fine orientations (children of its significant coarse samples), with per-particle GEMMs
     and direct backprojection. With several classes, the subset route is used for 3D classification when the dense
     route cannot take every particle (more than 150,000 fine orientations, e.g. healpix order 3), and for 2D and 3D
     classification with `--maxsig` (at most that many significant coarse samples per particle, where the dense route
     would compute all fine orientations). Each entry is projected with its class's reference and backprojected into
     its class; the scale-correction sums use each class's resolution mask, as in RELION. Before December 2026 these
     particles went through RELION's own fine pass (3D) or the dense route (2D); `RELION_FAST_SUBSET_MULTICLASS=0`
     restores this.

   Both routes compute exactly the statistics of RELION's `storeWeightedSums`: wdiff2 (sigma2
   noise), norm and scale corrections, offsets, pdf_direction, metadata, and so on.
4. **Local searches** (auto-refine after `--auto_local_healpix_order`) use per-particle
   orientation lists for the coarse pass as well.
5. **Cross-correlation first iteration** (`--firstiter_cc`) is supported.

   Backprojection of the subset route aggregates each particle's slices in a shared-memory hash table (4x4 pixel
   tiles) before adding them to the 3D arrays. For broad posteriors, the dense route's slice banks are accumulated
   once per iteration instead of once per batch.
6. **Per-particle host work**: images are read with all threads; orientation priors use cached direction vectors and
   an exact dot-product pre-filter; RELION's accuracy estimation runs on all threads (results identical).

Maximization step and per-iteration overheads:

* `BackProjector::reconstruct` runs on the GPU in double precision (cuFFT). This covers both the default
  `skip_gridding` branch and the iterative gridding branch, for the regularised maps, the unregularised half-maps and
  the final half-maps. If the GPU reconstruction is not possible (for example, not enough memory), the CPU code is used.
* The solvent-corrected FSC (`--solvent_correct_fsc`) is computed on the GPU of the first follower, instead of on the
  CPU of the leader. The random phases come from RELION's own random stream, in the same order.
* If a threaded FFTW library is found at build time (`libfftw3_threads`), the MPI leader uses threads for its
  remaining FFT work.

## Numerical equivalence

The fast binaries are meant to give the same answer as the standard ones, not an approximation of
it.

* Squared differences come from TF32 tensor-core GEMMs with FP32 accumulation; the decomposition
  is `|X - A P|^2 = |X|^2 - 2 Re<X, A P> + |A P|^2`. Set `RELION_FAST_TF32=0` to use full FP32
  GEMMs.
* Weights, significance thresholds, and all accumulated statistics follow RELION's definitions,
  including the order of the hidden variables.
* The GPU reconstruction tabulates every radius-dependent factor on the host with the same
  expressions as the CPU code. Per-voxel arithmetic avoids FMA contraction so it matches the host
  code, and RELION's complex-by-scalar division semantics are reproduced.

Validation compared continuation runs (`--continue` from the same `_optimiser.star`) of the standard and fast
binaries. Every type of iteration was tested: cross-correlation first iteration, global searches (dense and subset
routes), local searches, the final combined-halves iteration, and 3D classification (K=3).

| test | orientations equal (< 1 deg) | other |
|---|---|---|
| local search (20k, healpix 6) | 100% | LL identical; half-map corr 0.999999; FSC identical |
| final iteration (20k, Nyquist) | 100% | final map corr 0.99994; FSC difference < 0.001; same resolution |
| 3D classification K=3 (5k) | 99.9% | 99.96% same class; class distributions to 1e-4; map corr 0.999999 |
| 3D classification K=4, healpix 3, subset route vs RELION's fine pass (2k, 1 iteration) | 100% | 100% same class; map corr 1.00000; LL identical; group scales to 2e-4 |
| 2D classification K=200, `--maxsig 10`, subset vs dense route (20k, 1 iteration) | 100% (psi) | 99.97% same class; class averages corr 1.00000; LL identical; group scales to 4e-4 |
| same 3D test, 100k particles, 2 iterations (3 runs: new, old, old) | as old vs old | same class 91.0-92.6% (old vs old 92.9%); map corr 0.99962-0.99987 (old vs old 0.99971-0.99988); class distributions to 1e-3 |
| CC first iteration (20k) | 99.9% | half-map corr 0.99997 |

Two complete, independent auto-refinements (standard vs fast, same input and random seed) reach the same final
resolution (3.09 A, FSC=0.143 at 3.043 A and FSC=0.5 at 3.502 A). The FSC between their final maps is > 0.9 to 2.5 A,
and the median orientation difference is 0.39 deg. (RELION's own GPU code is not deterministic, because of GPU atomic
additions, so independent runs are not expected to be bit-identical.)

## Benchmarks

Cas9 dataset (box 256, 0.725 A/pixel), random 20,000-particle subset. 3D auto-refine (`--firstiter_cc --ini_high 20
--healpix_order 2 --auto_local_healpix_order 4 --offset_range 5 --offset_step 2 --solvent_correct_fsc
--low_resol_join_halves 40 --pad 2`), 3 MPI ranks x 6 threads, 1 x A100 80GB PCIe, particles on local SSD:

| | wall time | final resolution | FSC=0.143 / FSC=0.5 |
|---|---|---|---|
| relion_refine_mpi | 3542 s (59 min) | 3.09 A | 3.04 A / 3.50 A |
| relion_refine_fast_mpi | 333 s (5.6 min) | 3.09 A | 3.04 A / 3.50 A |

Full dataset (154,377 particles, same settings, same hardware):

| | wall time | final resolution | log-likelihood |
|---|---|---|---|
| relion_refine_mpi | 21983 s (6.1 h) | 2.729 A | 4.968360e10 |
| relion_refine_fast_mpi | 1860 s (31 min) | 2.729 A | 4.968360e10 |

Speed-up of single iterations (same starting point, both binaries):

| iteration | relion_refine_mpi | relion_refine_fast_mpi |
|---|---|---|
| global search, healpix 2 + oversampling (iteration 3) | 720-800 s | 14 s |
| 3D classification K=3, global search (5k particles) | 212 s | 9 s |
| late local searches + final iteration (3 iterations) | 397 s | 88 s |

The global-search iterations gain most (> 20x): they are dominated by the coarse and fine passes, which are now
GEMMs. Local searches and the final iteration gain about 5x: there, the remaining cost is mostly backprojection
(atomic additions into the 3D arrays, the same work as in RELION) and the per-iteration overheads (reconstruction,
FSC, writing files: about 2 s per iteration).

3D classification with alignment on a large data set (1,304,607 particles, box 72, 2.57 A/pixel, K=4,
`--healpix_order 3 --offset_range 3 --offset_step 2`, Blush, 3 MPI x 6 threads, one GPU; continued from its iteration
10):

| | per iteration | expectation step |
|---|---|---|
| `relion_refine_mpi`, one H200 (the original job: 25 iterations in 42 h) | 100-110 min | |
| `relion_refine_fast_mpi` before December 2026, one A40 | 28 min | 1639 s (1365 s in RELION's fine pass) |
| `relion_refine_fast_mpi`, one A40 | 12 min | 691 s (coarse pass 282 s, subset route 327 s) |

Peak memory of the whole job on the 100k-particle subset: 9 GB before, 3.7 GB now (RELION's fine pass kept large
per-particle arrays). On that subset, 3 MPI x 6 threads (two processes on the GPU) was fastest: expectation 56 s
per iteration, against 64-67 s with 2 x 9; 5 x 3 (four processes on one 48 GB GPU) runs out of GPU memory for this
job (K=4, healpix order 3), with or without the change.

Known remaining inefficiency: on large datasets, the first iteration at a finer healpix order can have thousands of
particles with very broad posteriors. Their slice banks are backprojected in several flushes (`RELION_FAST_DENSE_DEFER_GB`,
default 6 GB of GPU memory per rank). In the 154k run this iteration took 230 s, compared with 50-90 s for its
neighbours.

### 2D classification (EM and VDAM)

2D classification uses the same engine: reference projections become the 2D class averages, all classes are
handled in one GEMM per batch, and the scale-correction sums of every class are computed with class-masked GEMMs.
The gradient (VDAM) algorithm, `--grad`, is supported: the pseudo half-sets of the gradient are kept as separate
slice banks and the residual backprojection (SD - SW * P) is done on the GPU.

50,000 particles (box 120, 2.175 A/px), K=200, settings of the GUI defaults (EM: 25 iterations, MPI 3 x 6 threads;
VDAM: 200 mini-batch iterations, 1 process x 18 threads), 1 x A100:

| | relion_refine(_mpi) | relion_refine_fast(_mpi) |
|---|---|---|
| EM, one iteration (same starting point) | 172 s | 23 s |
| EM, complete run (25 iterations) | 3888 s | 612 s |
| VDAM, one mini-batch iteration | 12-14 s | 2.6-3 s |
| VDAM, final (all-particle) iteration | 214 s | 20 s |
| VDAM, complete run (200 iterations) | 1434 s | 268 s |

With `--maxsig` (EM), only the children of each particle's few significant coarse samples are computed (subset route):
1,931,525 particles, box 120, K=200, `--maxsig 10 --psi_step 12 --offset_range 5`, 3 MPI x 6 threads on one A40,
continued from iteration 10 of a run that took 106 min per iteration with `relion_refine_mpi` on an H200: expectation
step 1981 s with the dense route, 305 s with the subset route (one iteration in 6.3 min, including start-up).

The complete runs end in equivalent states (independent runs of 2D classification do not give identical classes):
EM 31 / 35 classes with more than 0.5% of the particles (standard / fast), median estimated resolution of the 50
largest classes 15.35 A in both, mean Pmax 0.414 / 0.410; VDAM 76 / 71 classes, 27.6 / 29.0 A, Pmax 0.344 / 0.338.
(The log-likelihoods of the two runs are not comparable: they jump with the current resolution, i.e. the number of
Fourier pixels used, which fluctuates between 8 and 10.5 A in both runs.)

Validation (continuations of both binaries from the same checkpoint):

| test | same class | same class and psi < 1 deg | other |
|---|---|---|---|
| EM, one iteration | 99.82% | 99.76% | same log-likelihood; class distributions to 3e-5; class averages corr >= 0.999994 |
| VDAM, 4 mini-batch iterations + final iteration | 99.55% | 99.39% | log-likelihood 6.014010e8 vs 6.014014e8; class averages corr >= 0.99999 |

## 3D classification without alignment (`--skip_align`)

RELION 5 has no GPU (or ALTCPU) expectation step for `--skip_align`: it switches them off, and *Use GPU
acceleration* then only moves the FFTs of the reference maps and Blush to the GPU. `relion_refine_fast` keeps
RELION's CPU expectation code for these runs and makes it, and everything around it, faster:

* **Particles** (output bit-identical to the standard code with one thread and a fixed random seed): FFTW plans and
  arrays are kept per thread (RELION made two new plans per particle inside a global lock); each image is normalised
  and shifted straight into the FFT input and masked there, with cached mask weights; the projection of each class
  made for the squared differences is reused for the weighted sums (it was computed twice); images are read by many
  threads.
* **Threads of the MPI leader**: the leader does not process particles or run Blush, so its share of the threads of
  a node goes to the followers there. With 3 MPI processes x 8 threads (24 CPUs), each of the 2 followers uses 12
  threads for the particles and for Blush, instead of 8 with 8 CPUs idle. `RELION_FAST_FOLLOWER_THREADS=0` keeps `--j`.
* **Reference maps and reconstructions**: FFTW threads are used (non-MKL builds). In RELION 5, `fftw_cleanup()`
  after each reconstruction destroys FFTW's threaded planner, so all later plans were single-threaded; this is
  avoided. The loops over the padded map (gridding correction, padding, sign change, copy within r_max) also use all
  threads.
* **Waiting without polling**: MPI processes that wait (the leader during the expectation step, the processes that
  have finished their classes in the maximization step) used to keep a CPU busy polling, which slowed the threads of
  the others (one polling process made Blush on 18 CPU threads 1.8x slower); they now sleep while they wait
  (`RELION_FAST_SLEEPY_WAIT=0`: as RELION). With Blush on the CPU and 3 x 6 on 18 CPUs: 223 s -> 190 s (20,000
  particles), 314 s -> 286 s (136,614 particles); no difference with 5 x 12 on 52 CPUs (136 s / 145 s, i.e. noise),
  where every class has its own MPI process and nobody waits long.
* **Blush** (classification): `relion_python_blush` runs `relion_blush_fast.py`, the same model and maths with a much
  faster preparation of its input (RELION's Blush resamples the whole padded box in float64 with a single-threaded
  640^3 FFT, while holding the GPU). Output equal to RELION's Blush within 2e-7 (relative). When the expectation step
  runs on the CPU, one Python process per MPI process serves all classes and iterations (python, torch and the model
  were loaded for every class, 3-4 s each; `RELION_FAST_BLUSH_PERSIST=0`: one process per class). Per class at box 320: 34 s -> 2.7 s with a GPU,
  44 s -> 7-12 s on 18-6 CPU cores (most of it is the neural network itself). The files written for it are sparse
  (identical contents, 23 MB instead of 526 MB on disk each).

Each iteration's wall-time line also gives the time spent reading images and in the particle loop.

Validation: with one thread and a fixed `--random_seed`, the output files are bit-identical to `relion_refine`
(2,000 particles, 3 iterations: class maps and data.star). With threads, RELION itself is not reproducible
(backprojection order); fast and standard runs differ from each other as much as two standard runs do (20,000
particles, K=4, Blush, same seed, iteration 5: map correlation 0.99965-0.99971 and 95.5 % of the particles in the
same class, against 0.99953-0.99963 and 94.7 % between two standard runs).

Benchmarks (box 320, 0.963 A/pixel, K=4, `--skip_align`, Blush, `--pad 2`):

| data, hardware | relion_refine_mpi | relion_refine_fast_mpi |
|---|---|---|
| 20,000 particles on local SSD, 3 MPI x 6 threads (18 CPUs), Blush on an A40 | 156-160 s per iteration | 20-23 s per iteration |
| 136,614 particles on /data1, 3 MPI x 8 threads on a 24-CPU node, Blush on the CPU, 4 iterations | 1415 s, 38 GB | 274 s, 17 GB |

MPI processes x threads (`relion_refine_fast_mpi` unless noted, the same 136,614 particles, K=4, 4 iterations,
Blush on the CPU, cpu partition; memory = peak resident memory of the whole job, without page cache):

| CPUs | MPI x threads | wall time | peak memory |
|---|---|---|---|
| 24 | 2 x 12 | 397 s | 9.3 GB |
| 24 | **3 x 8** | 282 s | 16.6 GB |
| 24 | 5 x 5 | 266 s | 32 GB |
| 24 | 9 x 3 | 306 s | 41 GB |
| 52 | 1 x 52 | 278 s * | 9.3 GB |
| 52 | 3 x 17 | 155 s | 13.2 GB |
| 52 | **5 x 12** | 118 s | 23.2 GB |
| 52 | 9 x 6 | 124 s | 40.5 GB |
| 52 | 13 x 4 | 194 s * | 61 GB |
| 52 | 5 x 12, `relion_refine_mpi` | 471 s | 75 GB |

(* on another node type; the other 52-CPU runs ran on the same node.)

With K classes, K+1 MPI processes give every class its own process in the maximization step (Blush,
reconstruction); more processes only add memory. On 24 CPUs, 3 x 8 is the better choice (5 x 5 is 6% faster but
needs twice the memory); on 52 CPUs, 5 x 12. Memory grows by about 5-8 GB per MPI worker at box 320 with K=4 (each
worker holds the K reconstructions at the padded size, plus Blush). Run-to-run variation between nodes of the same
type is about 15%.

CPU or GPU (20,000 particles on local disk, K=4, Blush, 5 iterations, 18 CPUs and one A40, `relion_refine_fast_mpi`):

| setup | total | per iteration (expectation, maximization) |
|---|---|---|
| no GPU, 3 x 6 (Blush on the CPU) | 190 s | 37-40 s (10 s, 26-29 s) |
| no GPU, 5 x 3 | 222 s | 42-44 s (12-14 s, 27-31 s) |
| *Use GPU acceleration*: Yes (`--gpu`), 3 x 6: maps and Blush on the GPU | 105 s | 19-21 s (8-10 s, 9-10 s) |
| no `--gpu`, but a GPU visible (Blush still uses it) | 114 s | 21-23 s |
| `relion_refine_mpi --gpu`, 3 x 6 | | 156-160 s |

With all 136,614 particles (same node, local disk, 4 iterations): 286 s without GPU (expectation 50-56 s and
maximization 27 s in iterations 3-4, peak memory 15.7 GB) and 218 s with `--gpu` (expectation the same,
maximization 9-10 s, 12.1 GB). With many particles the expectation step dominates, which runs on the CPU in both
cases: more CPUs help more than a GPU (52 CPUs, 5 x 12: 118 s; see the table above). On a 24-CPU node of the gpu
partition (one A40, 3 x 8, same 136,614 particles): 213 s without `--gpu` (Blush on the GPU anyway), 230 s with
`--gpu`, and 861 s with `relion_refine_mpi` (27.8 GB).

On the CPU, Blush takes 11-16 s per class and iteration at box 320 on 18-6 cores (mostly the network itself, which
cannot be made faster without changing its results), and the split into MPI processes and threads hardly matters.
RELION runs Blush on every GPU it can see (`--gpu -1` is passed when *Use GPU acceleration* is No), so on a GPU node
it uses the GPU anyway.

## Blush in 3D auto-refine

With `relion_refine_fast`, refinement Blush also goes through `relion_blush_fast.py`. RELION's Blush computes the
unfiltered and the filtered reconstruction of each half map on the whole padded box (640^3 at box 320), with
single-threaded float64 FFTs, while holding the GPU lock, so the two half maps queue for each other (about 25 s
each at box 320). The fast version computes them from the data within the current resolution, with multithreaded
FFTs, before taking the GPU lock. The model and the rest of the maths are the same:

* the reconstructions are equal to RELION's Blush within 1e-9 (relative; last-bit FFT rounding);
* the Blush output maps are equal within 1.5e-6 (FFT round-off passed through the network; RELION's own Blush is
  bit-reproducible);
* a 2,000-particle auto-refine (box 320, 3 MPI x 6 threads, one A40, same seed) followed the same path up to
  iteration 8 (half-map correlation 1.000000, same resolution), and differed by 0.999995 at iteration 10.

Timings and memory (box 320, padding 2, 2,000 particles, 3 MPI x 6 threads, A40):

| | RELION's Blush | relion_blush_fast.py |
|---|---|---|
| maximization step per iteration (both half maps) | 77-80 s | 14-15 s |
| complete auto-refine (12 iterations) | 914 s | 247 s |
| reconstructions of one Blush call, early / final iteration | 26 s / 27 s | 1.3 s / 9.6 s |
| peak memory of one Blush process (final iteration) | 19.9 GB | 11.2 GB |

The full data set (136,568 polished particles of the same sample, box 320, `--pad 2`, `--blush`, 3 MPI x 6 threads,
one A40, particles on local disk): the complete auto-refine took 88 min (22 iterations + the final one, 3.28 A;
expectation steps 3769 s, maximization steps 412 s in total), peak memory 36 GB (in the final iteration), up to
20.5 GB of GPU memory per worker process. Continued from the same checkpoint (iteration 10) for two iterations:

| | RELION's Blush | relion_blush_fast.py |
|---|---|---|
| maximization step, iterations 11 and 12 | 99.7 s, 70.5 s | 19.0 s, 19.1 s |
| peak memory of the job | 34.9 GB | 22.5 GB |
| half maps of iterations 11 and 12 | | correlation 1.000000 with RELION's Blush |

so RELION's Blush would have added 20-30 min to the 88 min. (For comparison, the original refinement of these
particles with `relion_refine_mpi`, without Blush and with `--pad 1`, took 2 h on the cluster.)

The two half maps run Blush at the same time in two MPI processes, so count the Blush memory twice when you set the
job's memory (box 400: about x2). `RELION_FAST_BLUSH_REFINE=0` runs RELION's Blush for refinement. (Note: when a
refinement is continued on the command line with `--continue`, `--blush` has to be given again; the GUI does this.)


## Fallbacks (iterations that use the standard code)

Multi-body refinement, helical refinement, subtomogram averaging, no `--gpu`, skip-align/rotate (with the CPU
speed-ups described above), local angular searches with more than one class, SOM / seed generation iterations,
reconstruct images, optics groups with different box or pixel sizes, and anisotropic magnification. In these
cases the run behaves exactly like `relion_refine`.

Fixed in December 2026: 3D classification with several classes could stop with "CUDA error: invalid configuration
argument" (more than 65535 orientations put in the y dimension of a kernel launch grid; now in x). The final
iteration of auto-refine could run out of GPU memory with large boxes (box 320, 2 processes on a 48 GB GPU): the
shifted images of up to 128 particles at full size and with all fine translations (7.4 GB) were not limited; they
are now kept below 1.5 GB (`RELION_FAST_SUBSET_SHIFTED_MB`). With several classes and scale correction, the choice
of the dense route's mode did not count the class-masked copy of the projection bank (and its 1.5 GB work array), so
early iterations with healpix order 3 on a single 48 GB GPU could run out of memory; it is counted now. The subset
route processes very broad posteriors in groups of at most 12.6 million (particle, orientation) entries.

## Environment variables (all optional)

| variable | default | meaning |
|---|---|---|
| `RELION_USE_FAST_REFINE` | false | default of the GUI option |
| `RELION_FAST_BATCH` | 2048 | particles per batch (per MPI rank) |
| `RELION_FAST_TF32` | 1 | 0 = use FP32 GEMMs |
| `RELION_FAST_GPU_RESERVE_GB` | 75% of free, max 64 | GPU memory kept for the fast engine |
| `RELION_FAST_LOCAL` | 1 | 0 = local-search iterations use the standard code |
| `RELION_FAST_CC` | 1 | 0 = cross-correlation iteration uses the standard code |
| `RELION_FAST_BATCHED_PREP` | 1 | 0 = per-particle image preparation (RELION's own code) |
| `RELION_FAST_GPU_RECONSTRUCT` | 1 | 0 = CPU reconstruction |
| `RELION_FAST_GPU_FSC` | 1 | 0 = solvent-corrected FSC on the leader's CPU (as in RELION) |
| `RELION_FAST_DENSE_DEFER` | 1 | 0 = backproject dense-route slice banks once per batch |
| `RELION_FAST_DENSE_DEFER_GB` | 6 | GPU memory used to collect broad-posterior particles before backprojecting |
| `RELION_FAST_BP_HASH` | 1 | 0 = plain atomic backprojection in the subset route |
| `RELION_FAST_SUBSET_SHIFTED_MB` | 1536 | GPU memory for the shifted images of a sub-batch of particles (fine passes) |
| `RELION_FAST_SUBSET_MULTICLASS` | 1 | 0 = no subset route with several classes (as before December 2026): 3D classification with more than 150,000 fine orientations uses RELION's fine pass for the particles the dense route does not take, 2D classification with `--maxsig` the dense route |
| `RELION_FAST_VERBOSE` | 0 | 1 = print detailed timings and route statistics (CPU expectation: time per stage) |
| `RELION_FAST_READ_THREADS` | max(16, threads) | threads reading the images of a batch (CPU expectation step) |
| `RELION_FAST_FFTW_THREADS` | 1 | 0 = single-threaded FFTW for reference maps and reconstructions (as in RELION) |
| `RELION_FAST_MAP_THREADS` | 1 | 0 = single-threaded loops when making the reference maps on the CPU |
| `RELION_FAST_BLUSH` | 1 | 0 = run RELION's own Blush (`relion_blush`) |
| `RELION_FAST_BLUSH_REFINE` | 1 | 0 = run RELION's own Blush for refinement (half maps) only |
| `RELION_FAST_SLEEPY_WAIT` | 1 | 0 = MPI processes poll while they wait (leader in the expectation step, maximization) |
| `RELION_FAST_BLUSH_THREADS` | node's threads / followers | CPU threads of Blush (when it runs without a GPU) |
| `RELION_FAST_BLUSH_PERSIST` | 1 | 0 = start `relion_python_blush` for every class (as RELION does) instead of once (CPU expectation step only) |
| `RELION_FAST_FOLLOWER_THREADS` | 1 | 0 = MPI followers use `--j` threads in the CPU expectation step (not the leader's too) |
| `RELION_FAST_SPARSE_EXTERNAL` | 1 | 0 = write the Blush/external reconstruction input files in full |
| `RELION_FAST_MAX_TIMING` | 0 | 1 = print the reconstruction time of each class |

## Code map

| file | contents |
|---|---|
| `src/apps/refine_fast.cpp`, `src/apps/refine_fast_mpi.cpp` | the binaries (set `MlOptimiser::fast_mode`) |
| `src/acc/acc_fast_expectation_impl.h` | fast expectation engine (`FastRefine::Engine`) |
| `src/acc/cuda/cuda_kernels/fast_kernels.cuh` | its CUDA kernels |
| `src/acc/cuda/cuda_fast_reconstruct.cuh` | GPU `BackProjector::reconstruct` |
| `src/acc/cuda/cuda_fast_expectation.h` | plain C++ interface used by `ml_optimiser(_mpi).cpp` |

Hooks in `ml_optimiser.cpp` and `ml_optimiser_mpi.cpp` are all guarded by `fast_mode`.

# relion_run_motioncorr_fast

`relion_run_motioncorr_fast` and `relion_run_motioncorr_fast_mpi` run RELION's own motion correction
(`--use_own`, the MotionCor2-like algorithm of `MotioncorrRunner::executeOwnMotionCorrection`) on the GPU. They take
the same arguments and write the same files: dose-weighted (and optionally non-dose-weighted) micrographs, power
spectra for CTFFIND, logs, shift plots, `corrected_micrographs.star`, `logfile.pdf`, and the per-movie motion model
STAR files that Bayesian polishing reads.

## Using it

* Command line: replace `relion_run_motioncorr(_mpi)` by `relion_run_motioncorr_fast(_mpi)`.
* GUI: *Motion correction*, Motion tab, **Use fast GPU motion correction?** (with *Use RELION's own implementation?*
  = Yes). Default through `RELION_USE_FAST_MOTIONCORR=true`.
* Resources: reading the movies is the limit. One MPI process per node (or per GPU) with 4-8 threads is enough;
  more nodes give more read bandwidth. If several MPI processes share a GPU, they take turns on it (node-local
  lock per GPU) and free its memory between movies, so any number of processes fits, but it is not faster.
  GPUs are given to the MPI processes of a node in turn; `--gpu 0:1:...` chooses them.
* GPU memory: about 12-16 GB per process for 4K EER movies (56 frames).
* Movies are read from where they are (for example through the usual symlink to the microscope storage). Copying them
  first is not needed.
* Several nodes: SLURM array tasks (independent single-node jobs) rather than MPI across nodes, which did not start
  reliably on our cluster (lost ORTE daemons, srun CPU binding errors). In the GUI: Running tab, **Number of SLURM
  array tasks** (see [Cluster set-up](#cluster-set-up-gui-defaults-and-slurm-submission)). On the command line:
  `--slurm_array` inside an array job, e.g. `sbatch --array=0-3 ... relion_run_motioncorr_fast ... --slurm_array`.
  Each task corrects one contiguous part of the movies that are still to be done; the last task to finish writes
  `corrected_micrographs.star` and `logfile.pdf` and reports the end of the job to the pipeline. If a task is
  stopped (wall-time limit, `scancel`, a node failure), the job is marked as failed; continuing it divides the
  movies that are left evenly over the tasks.
* If no GPU can be used (no GPU, or the CUDA driver fails), the fast binaries stop with an error rather than running
  the CPU code, which is about 100 times slower. `RELION_FAST_MOTIONCORR=0` runs the CPU code on purpose.

## What it does

Per MPI process, three stages run at the same time:

1. Reader threads read whole movie files into pinned memory, several files at a time with two streams each. On the
   NFS mount of the microscope storage this gave 1.2-1.8 GB/s per node, against 0.4 GB/s for one file at a time.
2. The GPU stage processes one movie:
   * EER (TIFF or BigTIFF) is parsed in memory; RELION's EER decoder is reproduced on the GPU. The 7-bit RLE stream is
     decoded in parallel: every 2048-bit chunk of a frame is decoded from each possible entry bit offset, a short pass
     per frame chains the chunks, and the electrons are summed per detector row in shared memory. The rendered frames
     are bit-identical to RELION's.
   * Other formats (MRC, TIFF) are decoded by the reader threads with RELION's own readers and kept as 8- or 16-bit
     integers when that is exact (counting detectors), which reduces the transfer to the GPU.
   * Gain, hot-pixel detection (mean + 6 sigma of the unaligned sum) and replacement, forward FFTs (cuFFT, batched),
     the power spectrum for CTF estimation, global alignment (`alignPatch`: cropped CCFs, parabolic sub-pixel peak,
     iterations until RMSD < 0.5 px), all 5 x 5 patches aligned in one batch, the 18-parameter polynomial motion
     model with RELION's acceptance checks, dose weighting, and the real-space interpolated sum.
   * Iterations work on the cropped Fourier block that the CCF uses; the total shift is applied to the full frames
     once (RELION shifts the full frames in every iteration; the result is the same up to rounding).
3. Two writer threads write the micrograph (float16 if requested), power spectrum, log, model STAR file and shift plot.

At the end, the per-movie STAR files are read with many threads and `logfile.pdf` is made in one Ghostscript pass at
the same time as `batch.pdf` (RELION concatenates the PDFs twice, which takes minutes for thousands of movies).

## Numerical equivalence

The algorithm and its parameters are RELION's. Differences come from floating-point rounding (cuFFT instead of FFTW)
and from the random choice of replacement values for hot pixels. Note that RELION's own result is not reproducible
either: two runs of the standard binary on the same movie differ because hot pixels are replaced by `rand()` in
OpenMP threads, and the patch alignment of single EER fractions (about 1.5 e/A^2 per frame) is chaotic. The CCF has a
large constant offset, so sub-pixel peak positions are sensitive to rounding, and patches near the 0.5 px tolerance
converge or not at random. With `--skip_defect` the standard binary is deterministic. There, in the first global iteration of a test
movie, the fast binary found the same integer CCF peak for 54 of 56 frames (the other two have near-equal peaks) with
a median sub-pixel difference of 0.013 px; the final global trajectories differed by 0.17 px rms, almost all of it in two of the last
frames.

Movies with more dose per frame are well conditioned, and there the two implementations agree almost exactly. K3 TIFF
movies (5760 x 4092, 40 frames, 6 x 4 patches, gao_bas21 settings, `--skip_defect`): micrographs correlate at 0.9999984
(FRC 1.0000 at all resolutions), global shifts agree within 0.002 px, power spectra within 2e-7.

The test that matters is downstream. 1500 movies of session 1 of ug27_ty16_wt_1xrna were motion-corrected with the fast
binary (settings of MotionCorr/job002). The 231,405 particles of Refine3D/job074 on these micrographs were
re-extracted unbinned (box 240, 0.725 A/px) from both the job002 micrographs and the fast ones, with the same
coordinates, and reconstructed with the job074 orientations (relion_reconstruct, C2, mask of MaskCreate/job038):

| micrographs | FSC = 0.5 | FSC = 0.143 | FSC (corrected) at 4.46 A / 3.95 A |
|---|---|---|---|
| standard (MotionCorr/job002) | 4.46 A | 3.87 A | 0.4390 / 0.1604 |
| relion_run_motioncorr_fast | 4.46 A | 3.87 A | 0.4425 / 0.1615 |

The orientations were refined against the standard micrographs, so any bias favours them.

Per-movie motion of 1800 job067 movies, corrected with the fast binary on H200, A40 and H100 GPUs, against job067
(`rlnAccumMotionTotal`): median 25.6 / 24.5 / 23.7 A for both, median absolute difference 0.05 A. 2-3% of the movies
differ by more than 5 A; these are the movies on which RELION's alignment also fails (totals of hundreds to thousands
of A, in job067 as well).

## Benchmarks

Falcon 4i EER movies (4096 x 4096, 900 fractions grouped by 16 = 56 frames, 557 MB each), read over NFS from the
microscope storage; job067 settings (5 x 5 patches, B-factor 150, dose weighting, power spectra, float16).

| | movies | wall time | per movie |
|---|---|---|---|
| MotionCorr/job067, relion_run_motioncorr_mpi, 12 x 5 threads, 1 node | 8123 | 13.3 h (+ 8 min for logfile.pdf) | 5.9 s |
| relion_run_motioncorr_fast, 1 process, 1 x A100 | 200 | 62 s | 0.31 s |
| relion_run_motioncorr_fast, 1 process, 1 x A100 | 1500 | 544 s (+ 70 s, old PDF code) | 0.36 s |
| relion_run_motioncorr_fast, 1 x H200 (compute node, 12 cores), with 2 other nodes reading at the same time | 600 | 264 s | 0.44 s |
| relion_run_motioncorr_fast, 1 x H100 (compute node, 12 cores), same time | 600 | 264 s | 0.44 s |
| relion_run_motioncorr_fast, 1 x A40 (compute node, 12 cores), same time | 600 | 417 s | 0.70 s |

K3 TIFF movies (5760 x 4092, 40 frames, LZW, 160 MB), 1 x A100: relion_run_motioncorr (6 threads) 23 s/movie for
3 movies, relion_run_motioncorr_fast (18 cores) 0.72 s/movie for 24 movies. Here the TIFF decompression on the CPU is the limit (the GPU
part takes 0.36 s); more cores make it faster.

The last three rows were one SLURM job array (one single-node job per part of the movie list). The three nodes read
3.3 GB/s together from the microscope storage; the H100 and H200 nodes 1.27 GB/s each, within the range measured
for one node alone (1.2-1.8 GB/s), so more nodes do give more throughput. On H100 and H200 the reading was still the limit; the A40 was limited by the GPU (0.67 s/movie of GPU
work). At 0.44 s per movie per node, the 8123 movies of job067 take about 1 h on one GPU node, or 15 min on four.

GPU time per movie (A100): EER transfer and decoding 0.06 s, patches 0.065 s, sums 0.04 s, dose weighting 0.02 s,
FFTs 0.04 s, global alignment 0.012 s; 0.25-0.3 s in total. The rest of the time is spent waiting for the files.

## Environment variables (motion correction)

| variable | default | meaning |
|---|---|---|
| `RELION_USE_FAST_MOTIONCORR` | false | default of the GUI option |
| `RELION_FAST_MOTIONCORR` | 1 | 0 = use the standard code (in the fast binaries) |
| `RELION_FAST_MC_READERS` | 4 | movie files read at the same time per process |
| `RELION_FAST_MC_READ_STREAMS` | 2 | parallel read streams per file |
| `RELION_FAST_MC_PREFETCH` | 2 | extra movies kept in memory ahead of the GPU |
| `RELION_FAST_MC_WRITERS` | 2 | writer threads per process |
| `RELION_FAST_MC_GPU_LOCK` | 1 | 0 = processes sharing a GPU do not take turns |
| `RELION_FAST_VERBOSE` | 0 | 1 = per-movie and per-stage timings |

## Not supported (the standard code is used)

Defect files (`--defect_file`), `--even_odd_split`, tilt series (tomography), and RELION built without CUDA.
(Without a usable GPU, the fast binaries stop with an error; see above.) EER
movies must be 4096 or 2048 pixels square (as in RELION); `--eer_upsampling 3` is not supported.

## Code map (motion correction)

| file | contents |
|---|---|
| `src/apps/run_motioncorr_fast.cpp`, `src/apps/run_motioncorr_fast_mpi.cpp` | the binaries (set `MotioncorrRunner::fast_mode`) |
| `src/motioncorr_runner_fast.cpp` | reader / GPU / writer pipeline, in-memory EER parsing, motion model (host) |
| `src/acc/cuda/cuda_motioncorr_fast.cu`, `.h` | GPU engine (`FastMCEngine`): EER decoding, alignment, dose weighting, sums |

# Particle extraction (relion_preprocess) and Topaz picking (relion_autopick)

These are changes to the standard programs; their output files are the same as before (checked byte for byte for the
particle stacks, and line by line for the STAR files, against RELION 5.0.1).

## Particle extraction

* **Particle stacks are written in one go.** RELION appended the particles of a micrograph to their stack one by one,
  each time reading the stack header, taking a file lock, rewriting the header and appending (about 2 opens and 2
  lock calls per particle). On our network file systems that made extraction about twice as slow as needed, and
  more MPI processes slowed each other down. The stack is now written to node-local storage (`$TMPDIR` or `/tmp`)
  with the same code, and copied to the job directory with one sequential write
  (`RELION_EXTRACT_LOCAL_STAGING=0` writes directly, as before).
* **More MPI processes are used.** `relion_preprocess_mpi --max_mpi_nodes` (processes above it did nothing) was 8,
  to protect the disks from the per-particle writes; it is now 64.
* **Re-extraction no longer scans all particles for every micrograph** (the particles of `--reextract_data_star` are
  grouped by micrograph once). Before, this took about 1.4 s per micrograph per process for 2.7 M particles: a
  re-extraction of 1.16 M particles took 7.8 h with 4 processes.
* **Bug fix (re-extraction):** particles without origin offsets (e.g. never refined) re-extracted at another pixel
  size got uninitialised values (or those of the previous particle) as rlnOriginX/YAngst; they are 0 now.

Benchmarks (Falcon 4i micrographs 4096 x 4096 float16, 362 particles per micrograph, box 240 rescaled to 120, float16,
output on /data1, CPU nodes):

| | RELION 5.0.1 | now |
|---|---|---|
| 40 micrographs, 1 process | 41.4 s | 22.0 s |
| 1000 micrographs, 8 processes (one node) | 131 s | 70 s |
| 1000 micrographs, 16 / 32 processes (one node) | (8 used) | 41 s / 28 s |
| re-extraction from 2.7 M particles, 40 micrographs, 1 process (incl. ~25 s reading the STAR file) | 80.6 s | 47.5 s |

## Topaz picking

Upstream RELION 5 runs `topaz extract` once per micrograph, which starts python, imports torch and loads the model
every time (about 5 s per micrograph). `relion_autopick` now gives topaz up to 100 micrographs per call
(`RELION_TOPAZ_BATCH=<n>`; 1 = one call per micrograph as before), and writes the coordinates after each call.
Same picks (coordinates and scores identical). Filament picking still uses one call per micrograph.

`scripts/relion_python_topaz_github` runs Topaz as released on GitHub (v0.3.21, unmodified checkout) with RELION's
python environment; `relion_env.sh` makes it the default "Topaz executable". Profiling `topaz extract` showed that 95 %
of its time is the non-maximum suppression (`topaz.algorithms.non_maximum_suppression`), a python loop over every
pixel of the score map above the threshold, about 0.8 s per micrograph; the CNN on the GPU takes about 0.05 s. The
wrapper replaces this one function at run time by the same algorithm compiled with numba
(`scripts/relion_topaz_fast_nms.py`: same sort order, neighbourhood, clipping and data types). The Topaz checkout is
not modified. Output files identical: 100 micrographs, 154437 picks, `cmp`; and 300 random score maps with many ties,
radii 0-24 and several thresholds. `RELION_TOPAZ_FAST_NMS=0` runs Topaz unchanged.

Benchmarks (default general model, threshold -6):

| 100 micrographs | time |
|---|---|
| one topaz call per micrograph (upstream RELION), 1 process, L40S | 5.5 s per micrograph |
| one call per process, 1 process, L40S | 99.7 s (Topaz 0.3.18 and 0.3.21 alike) |
| one call per process, 4 processes sharing the GPU, L40S | 36.6 s |
| (a locally modified Topaz, 1 process / 8 processes, L40S) | 91 s / 53 s; 99.0 % of the picks of the original |
| `topaz extract` alone on the 100 downscaled micrographs, H200: original / compiled NMS | 78.6 s / 10.0 s (incl. 2.6 s python start) |

| 300 micrographs, whole AutoPick job (incl. RELION's preprocessing), 4 processes, one L40S, compiled NMS | time |
|---|---|
| one job | 75 s |
| 2 array tasks (same GPU, one after the other) | 41 s + 43 s; picks identical to one job |

Topaz scores depend slightly on the GPU model (cuDNN): the same micrographs picked on an H200 NVL and on an L40S give
scores differing by up to 0.008 and a few different picks near the threshold. On one GPU, the results are identical
whatever the batching or array tasks.

## Topaz training

Profile of a training job (500 micrographs, 300 particles per micrograph, 8 workers, original Topaz v0.3.21, H200):
after every epoch, `topaz train` scores all regions of the test micrographs (1.06 x 10^8 for 101 micrographs) and
computes their average precision (`topaz.metrics.average_precision`), which sorts the (score, label) rows as a numpy
record array. numpy sorts record arrays with a generic field-by-field comparison: 95 s of every 114-s epoch; the
training steps took 17 s. `scripts/relion_topaz_fast_ap.py` (installed at run time by `relion_python_topaz_github`,
like the compiled NMS) computes the same score from a plain float32 sort: Topaz merges equal scores into one bucket
and counts positives exactly, so only the distinct scores and the positives per score matter. The score is identical
(bit for bit: 21 synthetic cases with many ties, and the real test sets of a training run, 96 s -> 2 s per epoch);
labels other than 0/1 or NaN scores use Topaz's function. `RELION_TOPAZ_FAST_AP=0` switches it off.

Before Topaz starts, `relion_autopick` preprocesses the training micrographs (RELION's equivalent of topaz
preprocess) and reads their pick files; this was done one micrograph at a time (and the pick files twice), and now
uses `--topaz_workers` threads (identical preprocessed micrographs).

| 500 training micrographs, 10 epochs, 8 CPUs, H200 NVL | before | now |
|---|---|---|
| RELION part (preprocessing, training lists) | 70 s | 11 s |
| epoch (training steps + test set) | 114 s | 16.5 s |
| whole job | 1374 s | 193 s |

The remaining epoch time is Topaz's training loop (1000 minibatches of 256 regions); the test AUPRC of the trained
models was the same within the run-to-run spread (the train/test split is random in every RELION run).

# TIFF movies: faster LZW decoding (all programs)

RELION reads TIFF images with the system's libtiff; libtiff 4.0 (RHEL 8) decodes LZW at about 330 MB/s per core, so a
K3 movie (40 frames of 5760 x 4092, 8-bit LZW, 160 MB) took 2.9 s of decoding. LZW strips without predictor are now
decoded by RELION itself (`src/tiff_lzw_fast.h`) from their raw bytes: same bytes, about 7 times faster (each
dictionary entry points at earlier output instead of a chain of prefixes). Everything else (other compressions,
predictors, fill order, files in the other byte order with 16- or 32-bit samples, old-style LZW, damaged data) is
decoded by libtiff as before, strip by strip. The rows are also converted straight into their Y-flipped place
instead of flipping the image afterwards. `RELION_FAST_TIFF=0` uses libtiff for everything.

One K3 movie, all frames through `Image::readTiffInMemory` (as fast motion correction and polishing read them): 1
thread 3.52 -> 0.99 s, 8 threads 0.59 -> 0.24 s. Fast motion correction on one H200 (96 movies from the page cache):
0.52 -> 0.33 s per movie (the GPU and writing now set the pace). Polishing, 12 micrographs, 16 threads: movie
reading 0.55 -> 0.33 s, wall time 25.6 -> 20.5 s; 1 thread: 57.6 -> 36.8 s for 4 micrographs. Checked identical:
the decoded images of 19 test files (none/LZW/deflate, predictors 1/2, 8/16/32-bit, both byte orders, 1/3/all rows
per strip, odd heights, the 4-bit packed K3 size, random and run-length data) and 7 movies of two data sets; the
outputs of fast motion correction (96 movies), and of polishing and standard motion correction with 1 thread (with
more threads they differ from run to run in RELION 5.0.1 too); damaged files give the same errors as before.

# Bayesian polishing (relion_motion_refine)

Changes to the standard program. With `--j 1` the output files are identical to RELION 5.0.1 (8 MRC and 6 STAR
files compared byte for byte; also with `--B_parts 20` and `RELION_POLISH_REUSE_FRAMES=0`). With more threads,
RELION 5.0.1 itself gives slightly different particles from run to run (defective pixels are filled with `rand()`
values from several threads), and so does this version.

Loading the movies took about 98 % of the time (the 18-h polishing job of the benchmark data set below spent 10.9 s
per movie in `loadMovie`):

* **TIFF movies are read whole and decoded by all threads** (they were read and decoded strip by strip by one
  thread); defect and hot-pixel lists are made once per movie instead of once per frame.
* **Frame combination decoded the whole movie once per frame**; it now decodes it once.
* **Motion estimation and frame combination share the loaded frames** of a micrograph (they were loaded twice), and
  the next movie is read in the background while the current one is processed.
* **Bug fix:** with a single frame (`--first_frame` = `--last_frame`), the frame offset was ignored.

Benchmark: 240 micrographs per run (K3, 40 frames, 4092 x 5760 LZW TIFF, 164 MB each, read cold from /data1), box 480
rescaled to 320, one 52-CPU node of the cpu partition; peak memory is anonymous memory (no page cache).

| MPI x threads | wall time | peak memory |
|---|---|---|
| RELION 5.0.1, 5 x 8 | 996 s | 35 GB |
| 1 x 52 | 804 s | 10.6 GB |
| 2 x 26 | 263 s | 17.9 GB |
| 4 x 13 | 188 s | 29.8 GB |
| 6 x 8 | 166 s | 39.3 GB |
| 13 x 4 | 167 s | 80 GB |
| 26 x 2 | 184 s | 153 GB |
| 6 x 8, `--B_parts 500` | 133 s | 40 GB |

Use 6-8 MPI processes x 6-8 threads per node (more processes add memory, about 6 GB each for these movies, without
gaining speed); several nodes can be used with more MPI processes. By default (`--B_parts` -1: all particles),
motion is first estimated on every micrograph to fit the B-factors and every movie is then loaded a second time to
combine the frames. With `--B_parts <n>` (*Additional arguments*), only the micrographs that hold the first *n*
particles are loaded twice; e.g. `--B_parts 10000` gives B-factors from 10000 particles and saves about 20 %.

Parameter training (`--params3` / `--params2`): after loading the training movies, a Nelder-Mead search fits the
motion of every training micrograph again for each parameter set. Two things made this slow: a micrograph has too
few particles to keep many threads busy within one fit (most of the time was spent waiting at OpenMP barriers),
and a program-wide lock around every L-BFGS run (`LBFGS::optimize`) let only one fit run at a time. Training now
fits several micrographs at the same time, one thread each, without that lock (the motion fit's objective function
belongs to the call; other callers keep the lock), and reads the next training movie in the background. On 59
micrographs (601 particles) from a 13,671-micrograph data set, 18 threads, 10 iterations: optimisation 35 -> 8 s,
movie loading from /data1 1.36 -> 0.83 s per movie; same parameters. The scores are identical to those of the old
loop with 1 thread (with more threads, the old loop's scores already differed from that in the last digits).

Start-up: before any work, polishing (and parameter training) checked every micrograph's motion STAR file and movie
twice, one file at a time. On a network file system with slow small-file reads this took 11 min 40 s for a
13,671-micrograph data set (about 20 files/s; once per MPI process). These checks now use 32 threads: 11 s with
the files in cache (same output).

| environment variable | effect |
|---|---|
| `RELION_POLISH_PREFETCH=0` | do not read the next movie in the background |
| `RELION_POLISH_REUSE_FRAMES=0` | load the frames again for frame combination |
| `RELION_POLISH_RECOMBINE_PER_FRAME=1` | old frame combination (one frame at a time; less memory, much slower) |
| `RELION_POLISH_TIMING=1` | print movie loading times |
| `RELION_POLISH_META_THREADS=n` | threads that read the per-micrograph motion STAR files at the start (default 32) |
| `RELION_POLISH_TRAIN_PARALLEL_MICS=0` | parameter training: one micrograph at a time, threads within each fit (old loop) |
| `RELION_SLURM_ARRAY_STALL_MINUTES=n` | SLURM array tasks: give up waiting for the B-factor micrographs after n minutes without progress (default 60) |

SLURM arrays (*Number of SLURM array tasks* on the Running tab, `--slurm_array`): see
[GPUs, partition and arrays](#gpus-partition-and-arrays). Polishing is limited by reading the movies, so array tasks
on several nodes add up (each task has its own node's CPUs and file system bandwidth). The B-factors and the final
shiny.star are computed from many small per-micrograph files, which are now read with 32 threads
(`RELION_POLISH_META_THREADS`), in the same order as before.

# Importing cryoSPARC particles (Import job, `relion_import --do_cryosparc`)

The Import job has a tab *cryoSPARC* that imports particles from a cryoSPARC job directly. It replaces
`csparc2star.py` from pyem plus the manual steps after it (`.mrc` stacks as `.mrc:mrcs`, a symbolic link to the
cryoSPARC job directory), and the pipeline records where the particles came from. It is a separate code path: the other
import modes are unchanged.

```
relion_import --do_cryosparc --i /path/to/CS-project/J282/J282_007_particles.cs --odir Import/job012/ --ofile particles.star
    [--cs_micrographs MotionCorr/job002/corrected_micrographs.star]   # assign the particles to these micrographs
    [--cs_flip_y auto|yes|no]          # default auto
    [--cs_no_shifts]                   # do not measure the shifts between the micrographs
    [--cs_for_reextraction]            # alignments for particles re-extracted from those micrographs
    [--cs_passthrough J282/J282_passthrough_particles.cs]   # default: found in the same directory
    [--cs_project /path/to/CS-project] # default: found above the .cs file
    [--particles_optics_group_name name]
```

What it does:
- Reads the `.cs` files (NumPy arrays) and the passthrough file with the same particles, joined by `uid`. It warns if
  a later iteration of the same job exists.
- Makes symbolic links `Import/jobNNN/J256 -> <project>/J256` for the job directories with the particle stacks (and
  micrographs), so the images are not copied. `.mrc` stacks are referenced as `.mrc:mrcs`.
- Orientations: cryoSPARC's rotation vectors become RELION's Euler angles as in pyem (identical to 7e-7). Offsets are
  multiplied by the pixel size of the *alignment* (`alignments3D/psize_A`). pyem uses the pixel size of the images,
  which is wrong when cryoSPARC aligned downsampled images, as in heterogeneous refinement. For a class of J302, the
  map from the importer's offsets agrees with cryoSPARC's class volume to 9.3 A (FSC 0.5); with pyem's offsets, to 22 A.
- Heterogeneous refinement: the most probable class, as `rlnClassNumber`. Also half-sets (`rlnRandomSubset`), the
  picking score (`rlnAutopickFigureOfMerit`) and filament information (filaments are untested).
- Alignments are taken from the main file if it has them, otherwise from the passthrough file (e.g. after reference-based
  motion correction or extraction).
- CTF: defocus, astigmatism angle and phase shift per particle; voltage, Cs (cryoSPARC's refined value), amplitude
  contrast, beam tilt and trefoil per optics group. Every exposure group becomes an optics group.

Checks: maps reconstructed by `relion_reconstruct` from imported particles agree with cryoSPARC's maps (K3: 27,800
particles to 4.05 A; Falcon 4i EER: 12,500 particles to 3.64 A, FSC 0.5 against cryoSPARC's full map).

## The Y axis: RELION and cryoSPARC

Both programs keep the particle images, coordinates and orientations consistent with *their own* micrographs: no
flip is needed as long as you use cryoSPARC's particle images or cryoSPARC's micrographs. A flip is only needed when the
particles are assigned to micrographs from another program, and then only for some movie formats:

| micrographs made from | by RELION's motion correction, compared with cryoSPARC's |
|---|---|
| TIFF movies (e.g. K3) | mirrored in Y: flip needed |
| EER movies (Falcon 4/4i) | same orientation: no flip |
| MRC movies | not tested |

This was measured on the same movies corrected by both programs: micrograph against micrograph, and cryoSPARC's particle
images looked up in the micrographs (correlation 0.9 at one position, 0.15 at the other). The two programs read the
rows of TIFF images in opposite order, and EER files in the same order. MotionCor2 is known to behave like RELION for
TIFF movies, but was not tested here.
pyem flips by default (`y = 1 - center_y_frac`), which is right for TIFF movies corrected by RELION but wrong for EER
movies and for cryoSPARC's own micrographs. Flipping never changes the hand of a map: the mirrored image of a
projection is a projection of the same map from the opposite side.

*Automatic* (the default) looks up particles of up to 12 micrographs in the new micrographs at both possible
positions. It decides from that, and stops with an error if it cannot. *Yes* or *No* overrides this, with a warning if
the test disagrees. Flipping changes only `rlnCoordinateY`, unless the alignments are for re-extraction (below).

## Assigning the particles to other micrographs (`--cs_micrographs`)

For example, to the same movies corrected by RELION, for re-extraction or Bayesian polishing:
- Micrographs are matched by name, without cryoSPARC's UID prefix and suffixes such as `_patch_aligned_doseweighted`.
  Particles of micrographs that are not in the STAR file are left out, with a warning.
- The optics groups get the names of the micrographs' optics groups, which re-extraction needs, plus their MTF and
  pixel sizes. If an optics group has several cryoSPARC exposure groups, they become `<name>-eg<N>`; re-extraction
  cannot find those names, so give them all the same name with `--particles_optics_group_name` if needed.
- **Micrograph shifts.** Motion correction in different programs places the same micrograph several pixels apart,
  because they align the frames to different reference frames. With RELION's micrographs: K3 standard deviations 7 and 6
  pixels, up to 28; EER 6 and 13 pixels, up to 45, the same for movies from the same position in the foil hole. The importer measures the shift of
  every micrograph by looking up up to 8 of its cryoSPARC particle images in it (correlation at about 8 A), and trusts it
  only if at least 2 particles alone agree within 3 pixels. The coordinates include the shift. This reads only the area
  around these particles in MRC micrographs (whole micrographs in other formats), with 48 threads: 3 minutes for a
  whole K3 data set (8,619 micrographs that were mostly not in the file cache, 491,000 particles; 2 micrographs could
  not be measured). Without shifts, the import takes a few seconds. Micrographs where the particles are not found (with heavy drift, for
  example) keep unshifted coordinates and are counted in the log. `--cs_no_shifts` skips this.

  Effect, for re-extracted K3 particles (500 micrographs, orientations from cryoSPARC): without shifts their map reaches
  10.3 A, with shifts 4.40 A (cryoSPARC's images 4.05 A). For EER particles from reference-based motion correction: 16.9
  A without, 6.9 A with shifts (cryoSPARC's images 3.64 A). The particles of these stacks keep a scatter of about
  1.5 pixels within each micrograph (their own motion), which a local refinement or polishing after re-extraction
  absorbs. K3 particles from patch motion scatter by 0.5 pixel.
- **Alignments for re-extraction** (`--cs_for_reextraction`). By default the orientations, offsets and astigmatism
  describe the cryoSPARC images that the STAR file points to, so the particles can be classified or refined as they
  are. With this option they describe particles that will be re-extracted from the new micrographs instead: if Y is
  flipped, rot+180, 180-tilt, -psi, -originY, -defocus angle, -beam tilt Y, -trefoil sin term; and the offsets
  include the sub-pixel parts of the micrograph shifts (RELION's extraction truncates coordinates, so they stay
  integers). Re-extract with *re-center refined coordinates* if you want centred particles. Checked: mirrored cryoSPARC
  images with flipped alignments give a map identical to the original one (FSC 1.00 at all resolutions); with the
  astigmatism not flipped it drops from 4.7 to 7.0 A. Re-extraction then puts K3 particles within 0.6 pixel (standard
  deviation per micrograph) of where cryoSPARC's images say they are.

## Aberrations

cryoSPARC's beam tilt (`ctf/tilt_A`) and trefoil (`ctf/trefoil_A`) become `rlnBeamTiltX/Y` and `rlnOddZernike`:

    rlnBeamTilt (mrad) = -tilt_A / (Cs in A) * 1000
    rlnOddZernike[5] (Z(3,3), cos 3phi) = 2 pi lambda^2 / 3 * trefoil_A[0]
    rlnOddZernike[2] (Z(-3,3), sin 3phi) = 2 pi lambda^2 / 3 * trefoil_A[1]

There is no documentation of cryoSPARC's conventions, so these were found by fitting the aberrations with RELION's
CTF refinement for imported particles without them, against cryoSPARC's half maps:
- 513,000 EER particles in one exposure group (J202): RELION's tilt times Cs is (-1412, 1760) A, cryoSPARC's tilt_A
  (1353, -1786) A; RELION's trefoil terms 0.303 and 0.098, the conversion gives 0.334 and 0.139.
- 66 exposure groups of the same data, each fitted by both programs: RELION's terms correlate with cryoSPARC's (beam
  tilt r = -0.83 and -0.84, trefoil +0.92 and +0.73), with slopes that are consistent with these conversions given the
  noise of both fits.
- K3 (J282, 200,000 particles): beam tilt Y within 2%, X within 18%.

Note the sign: pyem converts the beam tilt with the opposite sign (and leaves trefoil out).

Not transferred, with a warning:
- Tetrafoil (`ctf/tetra_A`): RELION's 4th-order fits of single exposure groups are too noisy to compare.
- Anisotropic magnification (`ctf/anisomag`): RELION finds hardly any anisotropy (0.07%) in K3 particles for which
  cryoSPARC reports 0.45%, and in the 66 EER exposure groups its values are 5 times smaller than cryoSPARC's and do
  not correlate with them (|r| < 0.25).
- `ctf/shift_A` (at most 0.05 A in these data).
Fit these with RELION's CTF refinement if they matter at your resolution.

Not tested: `.cs` files in cryoSPARC's newer compressed format (the importer stops with an error), filaments, MRC movies.

# Cluster set-up (GUI defaults and SLURM submission)

The GUI can give every job type resources that suit it on the cluster, so that most jobs are submitted without
touching the Running tab, and one SLURM template serves all job types. Files: `scripts/mskcc/relion_env.sh` (sourced
from `~/.bashrc`; see [README_MSKCC.md](README_MSKCC.md)) and `scripts/relion_slurm.sh` (the template).

## Nodes without GPUs

CMake copies the CUDA runtime libraries (cudart, cufft, curand, cublas, cublasLt; about 830 MB) into `lib/cuda` of
the build directory, and every binary looks there first (RPATH `$ORIGIN/../lib/cuda`). The GUI and all programs that
do not use a GPU therefore also run on nodes without CUDA (on our cluster: the CPU and interactive nodes have no
`/usr/local/cuda`; before, every RELION binary stopped with `error while loading shared libraries:
libcudart.so.12`). Programs that use a GPU still need a node with a GPU and its driver. CMake option:
`-DBUNDLE_CUDA_RUNTIME=OFF` to switch this off. Tested on a CPU node: relion_reconstruct, relion_postprocess,
relion_image_handler, relion_particle_symmetry_expand, relion_star_handler, relion_star_printtable, the GUI and
relion_display (up to opening the display), and the --help of the other programs.

## Defaults per job type (environment variables)

| variable | meaning |
|---|---|
| `RELION_<SETTING>` | default for all job types |
| `RELION_<SETTING>_<JOBTYPE>` | default for one job type: `MOTIONCORR`, `CTFFIND`, `AUTOPICK`, `EXTRACT`, `CLASS2D`, `INIMODEL`, `CLASS3D`, `REFINE3D`, `MULTIBODY`, `MOTIONREFINE` (Polish), `CTFREFINE`, `SUBTRACT`, `POST`, `RESMAP` (LocalRes), `MASKCREATE`, `CLASSSELECT`, `JOINSTAR`, `IMPORT`, `MANUALPICK`, `DYNAMIGHT`, `MODELANGELO`, `EXTERNAL`, `TOMO_...` |
| `RELION_OPTION_<variable>[_<JOBTYPE>]` | default of any job option, by its variable name in `job.star` (`_rlnJobOptionVariable`), e.g. `RELION_OPTION_use_gpu_REFINE3D=Yes` (Yes/No, true/false, 1/0 for switches) |

`<SETTING>` is one of `QSUB_NRMPI`, `QSUB_NRTHREADS`, `QSUB_NRGPU`, `QSUB_NRARRAY`, `QUEUE_USE`, `QUEUE_NAME`,
`QSUB_COMMAND`, `QSUB_TEMPLATE`, `QSUB_EXTRA<n>_DEFAULT`, `MINIMUM_DEDICATED`. Job settings saved in a project with
*Save job settings* take precedence, as do the settings of an existing job that is selected in the GUI.

## GPUs, partition and arrays

New fields and template variables:

| GUI (Running tab) | template | |
|---|---|---|
| Number of GPUs (if used) | `XXXgpusXXX` | GPUs to request; 0 if the job does not use GPUs with the options chosen (e.g. AutoPick with LoG, *Use GPU acceleration* = No). `#SBATCH` lines with `XXXgpusXXX` are then left out: on our cluster any `--gres=gpu` request, even `gpu:0`, moves a job to the gpu partition. |
| Queue name `auto` | `XXXqueueXXX` | `RELION_QUEUE_AUTO_GPU` or `RELION_QUEUE_AUTO_CPU` (default gpu, cpu) depending on the GPUs; `RELION_QUEUE_AUTO_GPU_SHORT` / `_CPU_SHORT` (e.g. `gpushort,gpu`) if the wall time is at most `RELION_QUEUE_AUTO_SHORT_TIME`. The wall time is the extra field whose label mentions "time" (or `RELION_QSUB_TIME_EXTRA=<n>`). Jobs that fit the 2-h short partitions usually start much sooner (SLURM estimate for a 1-GPU job: 13:00 in gpushort,gpu against 18:40 in gpu). |
| Number of SLURM array tasks (Motion correction, CTF estimation, Auto-picking, Particle extraction, Bayesian polishing) | `XXXarrayXXX` (`0-<n-1>`), `XXXarraytasksXXX` | The job runs as n independent array tasks with the resources of the Running tab each (e.g. 4 tasks x 16 MPI processes). Templates without `XXXarrayXXX` get `#SBATCH --array=0-<n-1>` and `#SBATCH --open-mode=append` added after their `#SBATCH` lines; lines with `XXXarrayXXX` are left out for jobs that are not arrays. Motion correction needs the fast GPU version; topaz training and polishing parameter training run as one job. |

Array tasks (`--slurm_array`, `src/slurm_array.h`): task k of n processes the k-th contiguous part of the
micrographs that are still to be done (all of them, or with `--only_do_unfinished` those without output files). The
first task to start stores that list in `<job>/.slurm_array_<id>/todo` (written to a file of its own and hard-linked,
so exactly one list wins and it is always complete), and every task divides the stored list, so that tasks that start
later, when others have already processed micrographs, still agree on the division. When its part is done, a task
writes `<job>/.slurm_array_<id>/task<k>.done`. The task that finds all markers
(and claims the output with an exclusively created file, so that exactly one does) writes the joined output files
(corrected_micrographs.star, micrographs_ctf.star, autopick.star, particles.star, logfile.pdf) and reports the end of
the job to the pipeline; the other tasks end without RELION_JOB_EXIT_* files. A task that stops early never writes its
marker: the template marks the job as failed, and continuing it divides what is missing (`--only_do_unfinished`)
evenly over the tasks of the new array; the files of the stopped run are removed when the continued job finishes.

Bayesian polishing divides the work differently, because its frame combination needs B-factors from the motion of
the B-factor micrographs (all micrographs, or those of the first `--B_parts` particles). The first task stores two
lists: the B-factor micrographs (stage 1: motion and FCCs), and the other micrographs' motion plus the frame
combination of all micrographs (stage 2). Each list is cut into blocks (at most 8 per process), and every process (MPI
processes of all tasks) claims blocks with exclusively created files: first its own share, then any block that no one
has started, from the end of the list. Tasks that start late therefore take fewer micrographs, and no task waits for
a fixed part that another one has not reached. Before stage 2, every process waits until all stage-1 blocks are
done (by any task), then computes the B-factors itself; one of them writes bfactors.star. If no stage-1 block
finishes for `RELION_SLURM_ARRAY_STALL_MINUTES` (default 60), e.g. because a task was stopped, the waiting tasks end
with an error; continuing the job processes the rest. Tested with fake SLURM variables on 12-36 micrographs: tasks
started together, staggered or one 90 s late, MPI processes within tasks, `--B_parts`, a killed task followed by
Continue; the output of 3 tasks with 1 thread each was identical to that of 3 MPI processes (B-factors, shiny.star,
tracks, image data).

The template (`scripts/relion_slurm.sh`) also handles jobs that SLURM stops: at the wall-time limit or on
`scancel`, SLURM sends SIGTERM only to the batch script and kills everything 30 s later, so the script runs RELION in
its own process group and passes the signal on; if the command ends with an error and RELION wrote no
`RELION_JOB_EXIT_*` file (wall time, memory limit, crash), the script writes `RELION_JOB_EXIT_FAILURE`, so that the
GUI shows the job as failed instead of running.

Tasks of an array append to the same `run.out` and `run.err` from different nodes; on our file systems, lines
written by two nodes at the same moment can be lost, so the task that writes the output files also prints one line
per task (node, movies, time).

Progress bar: every process writes the number of micrographs it has done to `<job>/.slurm_array_<id>/progress.<task>.<rank>`
(at most every 10 s), and the first process of the lowest-numbered task that is still running shows one bar for all
tasks: the micrographs done by all of them, the time since the first task started and the predicted total time (from
the current rate of the running processes, so tasks that have not started yet are not counted until they start).
When that task has finished its part, the next running task continues the bar; the process that completes the last
micrograph of the job ends it ("yum!"). (Before, the bar was that of the first task, which often finished long before
the job when tasks started minutes apart.) Messages of other tasks start on a new line.

Tested through the pipeline (relion_pipeliner, same code as the GUI): motion correction as 3 array tasks (3 L40S
nodes in gpushort, started together; the last task wrote the output files and the job finished normally), 3D
classification with 3 MPI processes x 5 threads on one H200 (gpushort).

## Defaults for our cluster (`scripts/mskcc/relion_env.sh`)

GPU nodes have 4 GPUs and 56-64 cores (or 8 GPUs and 64-128 cores), so a 1-GPU job with at most 14 cores and
240 GB leaves room for three others on the node. All MPI processes run on one node.

| job | MPI x threads | GPUs | memory | wall time | partition |
|---|---|---|---|---|---|
| Motion correction (fast) | 1 x 12, 4 array tasks | 1 per task | 48G | 2:00:00 | gpushort,gpu |
| CTF estimation | 16 x 1, 2 array tasks | - | 32G | 1:00:00 | cpushort,cpu |
| Auto-picking | 4 x 1, 4 array tasks | 1 per task (topaz, templates), 0 (LoG) | 64G | 2:00:00 | gpushort,gpu / cpushort,cpu |
| Extraction | 16, 4 array tasks | - | 64G | 2:00:00 | cpushort,cpu |
| 2D classification (VDAM), initial model | 1 x 12 | 1 | 64G | 12:00:00 | gpu |
| 3D classification, 3D auto-refine | 3 x 5 | 1 | 128G | 1-00:00:00 | gpu |
| Multi-body | 3 x 5 | 1 | 128G | 2-00:00:00 | gpu |
| Polishing | 6 x 8 | - | 96G | 12:00:00 | cpu |
| CTF refinement | 3 x 12 | - | 64G | 12:00:00 | cpu |
| Import, manual picking, selection, join, mask creation, post-processing | run where the GUI runs | | | | |

Fast binaries and *Use GPU acceleration* are on by default. The motion-correction and refinement values come from
the benchmarks above (motion correction is limited by reading the movies, about 1.3 GB/s per node; 3D refinement
and classification use one GPU well with two worker processes; polishing: see
[Bayesian polishing](#bayesian-polishing-relion_motion_refine), about 6.5 GB per MPI process for 40-frame K3 movies).
The values for CTF refinement were not benchmarked.

Memory measured in these benchmarks (peak resident memory of all processes of the job, without page cache; the
memory that SLURM's accounting reports, MaxRSS in `sacct`, includes the page cache here and usually equals the
requested memory, so it cannot be used to size jobs):

| job | settings | peak memory |
|---|---|---|
| 3D auto-refine with Blush | 136,568 particles, box 320, `--pad 2`, 3 MPI x 6 threads | 22 GB (36 GB in the final iteration) |
| 3D auto-refine with RELION's Blush (for comparison) | same | 35 GB in iteration 11-12 |
| 3D classification without alignment, Blush | 136,614 particles, box 320, K=4, 3 x 8 / 5 x 12 | 17 GB / 23 GB |
| 3D classification without alignment, `relion_refine_mpi` (for comparison) | same, 3 x 8 / 5 x 12 | 38 GB / 75 GB |
| Polishing | 40-frame K3 movies (4092 x 5760), 6 x 8 | 39 GB (about 6.5 GB per MPI process) |

The large arrays of refinement and classification grow with the box size cubed (box 400: about twice box 320) and,
for classification, with the number of classes per worker process; the polishing memory grows with the movie size.

3D classification without alignment (`--skip_align`) does not use a GPU for the particles (see
[above](#3d-classification-without-alignment---skip_align)). To run it on the cpu partition, set *Use GPU
acceleration* to No, and on the Running tab K+1 MPI processes (or 3 on small nodes) with the node's CPUs shared
between them, and less memory: 136,614 particles at box 320, K=4, with Blush took 17 GB with 3 x 8 (24 CPUs) and
23 GB with 5 x 12 (52 CPUs); allow about 8 GB per worker process plus 25% (more for larger K or boxes).

