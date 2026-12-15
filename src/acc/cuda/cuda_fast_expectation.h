#ifndef CUDA_FAST_EXPECTATION_H_
#define CUDA_FAST_EXPECTATION_H_
/*
 * Public entry points of the batched ("fast") CUDA expectation step used by relion_refine_fast.
 * Plain C++ header (no CUDA types) so that ml_optimiser.cpp can call into the CUDA library.
 */
#include <string>
#include <cstdlib>
class MlOptimiser;

// Developer diagnostics of relion_refine_fast (timings, routes) are printed when RELION_FAST_VERBOSE=1
inline bool fastVerbose()
{
	static int v = -1;
	if (v < 0) { const char *e = getenv("RELION_FAST_VERBOSE"); v = (e != NULL && atoi(e) > 0) ? 1 : 0; }
	return v == 1;
}

// Can the fast path handle the current iteration? If not, 'why' gives the reason.
bool fastCudaSupported(MlOptimiser *baseMLO, std::string &why);
// Batched expectation for particles [my_first_part_id, my_last_part_id] (sorted ids)
void fastCudaExpectationSomeParticles(MlOptimiser *baseMLO, long int my_first_part_id, long int my_last_part_id);
// End of the expectation step (backprojects accumulated slice banks); call before reading back the backprojectors
void fastCudaFinaliseExpectation(MlOptimiser *baseMLO);
// Print / free per-rank engine
void fastCudaPrintStats(MlOptimiser *baseMLO);
void fastCudaFreeEngine(MlOptimiser *baseMLO);

// Device used by this rank's fast engine (-1 if none yet)
int fastCudaDevice(MlOptimiser *baseMLO);
// GPU version of BackProjector::reconstruct (3D, gridding). Returns false if not handled (caller must then use the CPU code).
class BackProjector;
template<typename T> class MultidimArray;
bool fastCudaReconstructBP(BackProjector &bp, MultidimArray<double> &vol_out, int max_iter_preweight, bool do_map,
		const MultidimArray<double> &tau2, double tau2_fudge, double normalise, int minres_map, int device_id);
// GPU solvent-corrected FSC (MlOptimiserMpi::reconstructUnregularisedMapAndCalculateSolventCorrectedFSC, single body)
class FileName;
bool fastCudaSolventCorrectedFSC(const FileName &fn1, const FileName &fn2, const FileName &fn_mask, unsigned long random_seed, int iter,
		double pixel_size, bool verbose, MultidimArray<double> &fsc_out, int device_id);

#endif
