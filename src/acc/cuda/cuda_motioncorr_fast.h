#ifndef CUDA_MOTIONCORR_FAST_H_
#define CUDA_MOTIONCORR_FAST_H_
/*
 * GPU engine of relion_run_motioncorr_fast: RELION's own motion correction algorithm
 * (MotioncorrRunner::executeOwnMotionCorrection) on the GPU, with EER decoding on the GPU.
 * Plain C++ interface (no CUDA types).
 */
#include <vector>
#include <string>
#include <cstddef>

struct FastMCEER
{
	// EER frames: compressed stream of each raw frame (byte offset/size in the compacted buffer)
	std::vector<long long> frame_start, frame_size;
	int width = 0, height = 0;        // detector size (4K)
	int rle_bits = 7, subpixel_bits = 4;
	int upsampling = 1;               // 1: render at detector size (4K), 2: 8K, -1: 2K
};

struct FastMCPatchResult
{
	int x_start, x_end, y_start, y_end, x_center, y_center;
	bool converged;
	std::vector<double> xshifts, yshifts;   // per group
	std::vector<double> rmsd;               // per iteration
};

class FastMCEngine
{
public:
	FastMCEngine(int device);
	~FastMCEngine();

	int device;
	std::string last_error;

	// Gain (multiplicative, nx * ny, row-major y, x), uploaded once
	bool setGain(const float *gain, int nx, int ny);

	// Frames: from EER (compacted buffer in host memory) with grouping, or from host float frames
	bool loadEER(const unsigned char *buf, size_t bytes, const FastMCEER &eer, const std::vector<int> &frames, int eer_grouping);
	bool loadFrames(const std::vector<const float*> &frames, int nx, int ny);
	// n frames stored contiguously as uint8 (type 1), uint16 (type 2) or float (type 4)
	bool loadFramesTyped(const void *buf, int type, int nx, int ny, int n);

	// Gain multiplication, unaligned-sum statistics and hot pixel replacement (RELION's rules)
	bool gainAndHotPixels(bool apply_gain, bool skip_defect, int hotpixel_sigma, int d_max,
			double &mean, double &stddev, double &threshold, std::vector<int> &hot_x, std::vector<int> &hot_y);

	// Forward FFT of all frames (normalised as NewFFT::FourierTransform); with out_nx/out_ny smaller than the
	// frames, the transforms are cropped (early binning, cropInFourierSpace) and nx/ny become out_nx/out_ny
	bool forwardFFT(int out_nx = 0, int out_ny = 0);

	// Power spectrum for CTF estimation (as executeOwnMotionCorrection); out: ps_size^2
	bool powerSpectrum(int grouping_for_ps, int ps_size, double angpix, std::vector<float> &ps, double &ps_angpix);

	// Global alignment on the full frames (MotioncorrRunner::alignPatch); Fourier frames are shifted in place
	bool alignGlobal(double scaled_B, double ccf_downsample, int max_iter, std::vector<double> &xshifts, std::vector<double> &yshifts,
			std::vector<double> &rmsd_log, bool &converged);

	// Inverse FFT of the (globally aligned) frames to real space
	bool toRealSpace();

	// Local alignment: patches of frame groups
	bool alignPatches(int patch_x, int patch_y, const std::vector<int> &group_start, const std::vector<int> &group_size,
			double scaled_B, double ccf_downsample, int max_iter, std::vector<FastMCPatchResult> &patches);

	// Dose weighting of the Fourier frames (MotioncorrRunner::doseWeighting) and inverse FFT to the real-space frames
	bool doseWeightToReal(const std::vector<double> &doses, double apix);

	// Sum of the real-space frames with the local motion model (realSpaceInterpolation_ThirdOrderPolynomial)
	// coeffX/coeffY: 18 coefficients of ThirdOrderPolynomialModel (empty: plain sum)
	bool realSpaceSum(const std::vector<double> &coeffX, const std::vector<double> &coeffY, std::vector<float> &sum);

	// Free the large per-movie buffers
	void releaseMemory();

	// Wait for all GPU work of this engine (for timings)
	void sync();

	int nx = 0, ny = 0, nframes = 0;

private:
	void *impl;
};

int fastMCDeviceCount(std::string *error = nullptr);   // error: CUDA error when no device can be used
std::string fastMCDeviceBusId(int device);   // PCI bus id (identifies a GPU across processes)
void *fastMCHostAlloc(size_t bytes);   // pinned host memory (NULL on failure)
void fastMCHostFree(void *p);

#endif
