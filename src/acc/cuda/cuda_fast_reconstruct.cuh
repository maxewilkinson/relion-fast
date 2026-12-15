#ifndef CUDA_FAST_RECONSTRUCT_CUH_
#define CUDA_FAST_RECONSTRUCT_CUH_
/*
 * relion_refine_fast: GPU version of BackProjector::reconstruct() (3D reference, iterative gridding
 * pre-weighting, windowToOridimRealSpace, softMaskOutsideMap, griddingCorrect) in double precision.
 *
 * Every per-voxel expression is evaluated exactly as in the CPU code; radius-dependent factors
 * (blob kernel, MAP term, sinc^2, raised cosine) are tabulated on the host per integer squared radius
 * with the very same host expressions. The FFTs use cuFFT (double) instead of FFTW, so results agree
 * with the CPU code to floating-point round-off (~1e-15 relative).
 *
 * Only used by relion_refine_fast(_mpi); returns false (and the caller falls back to the CPU code) for
 * any configuration it does not handle.
 */

#include <cufft.h>
#include <chrono>
#include <cuda_runtime.h>
#include "src/backprojector.h"
#include "src/acc/cuda/cuda_fast_expectation.h"

namespace FastRecon
{

#define FR_CHECK(x) do { cudaError_t e__ = (x); if (e__ != cudaSuccess) { \
	std::cerr << "CUDA error " << cudaGetErrorString(e__) << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
	return false; } } while(0)
#define FR_CUFFT(x) do { cufftResult r__ = (x); if (r__ != CUFFT_SUCCESS) { \
	std::cerr << "cuFFT error " << (int)r__ << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
	return false; } } while(0)

// FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM index convention
__device__ __forceinline__ int fftwIdx(int k, int xs, int zs) { return (k < xs) ? k : k - zs; }

// tComplex<double> /= double goes through complex division: (re*d)/(d*d) (host code has no FMA contraction)
__device__ __forceinline__ double2 cdivScalar(double2 v, double d)
{
	double cd = __dmul_rn(d, d);
	return make_double2(__ddiv_rn(__dmul_rn(v.x, d), cd), __ddiv_rn(__dmul_rn(v.y, d), cd));
}

// Fweight (decentred, MAP term, /normalise), Fnewweight (mask), Fdata (decentred data / normalise)
__global__ void fr_init(const double * __restrict__ weight_c, const double2 * __restrict__ data_c,
		int cz, int cy, int cx, int czinit, int cyinit,
		double * __restrict__ Fw, double * __restrict__ Fnw, double2 * __restrict__ Fd,
		int Z, int Y, int X, int max_r2, int do_map,
		const int * __restrict__ map_mode, const double * __restrict__ map_val, double normalise, int gridding)
{
	size_t n = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
	size_t N = (size_t)Z * Y * X;
	if (n >= N) return;
	int j = n % X;
	int i = (n / X) % Y;
	int k = n / ((size_t)X * Y);
	int kp = fftwIdx(k, X, Z), ip = fftwIdx(i, X, Y), jp = j;
	int r2 = kp * kp + ip * ip + jp * jp;
	double w = 0.;
	double2 d = make_double2(0., 0.);
	if (r2 <= max_r2)
	{
		size_t src = ((size_t)(kp - czinit) * cy + (ip - cyinit)) * cx + jp;
		w = weight_c[src];
		d = data_c[src];
	}
	if (do_map && r2 < max_r2)
	{
		int mode = map_mode[r2];
		if (mode == 1)
			w += map_val[r2];
		else if (mode == 2)
		{
			double invtau2 = (w > 1e-20) ? 1. / (0.001 * w) : 0.;
			w += invtau2;
		}
	}
	if (gridding)
	{
		w /= normalise;
		d = cdivScalar(d, normalise);
		Fnw[n] = (r2 < max_r2) ? 1. : 0.;
	}
	Fw[n] = w;
	Fd[n] = d;
}

// skip_gridding: Fconv /= max(Fweight, radavg_weight[ires]) (no change where that weight is zero)
__global__ void fr_skip_divide(double2 * __restrict__ Fd, const double * __restrict__ Fw, const double * __restrict__ radavg,
		int Z, int Y, int X, int r_max, double pf)
{
	size_t n = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
	size_t N = (size_t)Z * Y * X;
	if (n >= N) return;
	int j = n % X;
	int i = (n / X) % Y;
	int k = n / ((size_t)X * Y);
	int kp = fftwIdx(k, X, Z), ip = fftwIdx(i, X, Y), jp = j;
	int r2 = kp * kp + ip * ip + jp * jp;
	int ires = (int)(sqrt((double)r2) / pf);
	double w = fmax(Fw[n], radavg[(ires < r_max) ? ires : (r_max - 1)]);
	if (w != 0.)
		Fd[n] = cdivScalar(Fd[n], w);
}

// skip_gridding radial average of the weights: sums and counts per shell (r2 < round_max_r2, ires = FLOOR(sqrt(r2)/pf))
__global__ void fr_radavg(const double * __restrict__ Fw, int Z, int Y, int X, int round_max_r2, double pf, int r_max,
		double *radavg, double *counter, int *bad)
{
	size_t n = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
	size_t N = (size_t)Z * Y * X;
	if (n >= N) return;
	int j = n % X;
	int i = (n / X) % Y;
	int k = n / ((size_t)X * Y);
	int kp = fftwIdx(k, X, Z), ip = fftwIdx(i, X, Y), jp = j;
	int r2 = kp * kp + ip * ip + jp * jp;
	if (r2 >= round_max_r2) return;
	int ires = (int)(sqrt((double)r2) / pf);
	if (ires >= r_max) { *bad = 1; return; }
	atomicAdd(&radavg[ires], Fw[n]);
	atomicAdd(&counter[ires], 1.);
}

__global__ void fr_conv_init(const double * __restrict__ Fw, const double * __restrict__ Fnw, double2 * __restrict__ Fc, size_t N)
{
	size_t n = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
	if (n >= N) return;
	Fc[n] = make_double2(Fnw[n] * Fw[n], 0.);
}

// convoluteBlobRealSpace: multiply real-space array by tab_ftblob(rval)/normftblob
__global__ void fr_blob_mul(double * __restrict__ R, int P, const double * __restrict__ tab)
{
	size_t n = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
	size_t N = (size_t)P * P * P;
	if (n >= N) return;
	int padhdim = P / 2;
	int j = n % P;
	int i = (n / P) % P;
	int k = n / ((size_t)P * P);
	int kp = (k < padhdim) ? k : k - P;
	int ip = (i < padhdim) ? i : i - P;
	int jp = (j < padhdim) ? j : j - P;
	R[n] *= tab[kp * kp + ip * ip + jp * jp];
}

// After the forward FFT: Fconv /= size ; Fnewweight /= max(1e-6, |Fconv|) inside max_r2
__global__ void fr_update(const double2 * __restrict__ Fc, double * __restrict__ Fnw, int Z, int Y, int X, int max_r2, double size)
{
	size_t n = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
	size_t N = (size_t)Z * Y * X;
	if (n >= N) return;
	int j = n % X;
	int i = (n / X) % Y;
	int k = n / ((size_t)X * Y);
	int kp = fftwIdx(k, X, Z), ip = fftwIdx(i, X, Y), jp = j;
	if (kp * kp + ip * ip + jp * jp < max_r2)
	{
		double2 c = cdivScalar(Fc[n], size);
		double w = fmax(1e-6, sqrt(__dadd_rn(__dmul_rn(c.x, c.x), __dmul_rn(c.y, c.y))));
		Fnw[n] /= w;
	}
}

// Fconv = Fdata * Fnewweight, windowed into the padoridim FFTW array (windowFourierTransform, growing) and
// CenterFFTbySign'ed. G must be zero-initialised.
__global__ void fr_window_up(const double2 * __restrict__ Fd, const double * __restrict__ Fnw, int gridding,
		int Z, int Y, int X, double2 * __restrict__ G, int D)
{
	size_t n = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
	size_t N = (size_t)Z * Y * X;
	if (n >= N) return;
	int j = n % X;
	int i = (n / X) % Y;
	int k = n / ((size_t)X * Y);
	int kp = fftwIdx(k, X, Z), ip = fftwIdx(i, X, Y), jp = j;
	long wmax_r2 = (long)(X - 1) * (X - 1);
	if ((long)kp * kp + (long)ip * ip + (long)jp * jp > wmax_r2) return;
	double2 v = Fd[n];
	if (gridding)
	{
		double w = Fnw[n];
		v.x = __dmul_rn(v.x, w); v.y = __dmul_rn(v.y, w);
	}
	int DX = D / 2 + 1;
	int kk = (kp < 0) ? kp + D : kp;
	int ii = (ip < 0) ? ip + D : ip;
	if ((kk ^ ii ^ jp) & 1) { v.x = -v.x; v.y = -v.y; }
	G[((size_t)kk * D + ii) * DX + jp] = v;
}

// Real-space window (ori_size^3 centred box of the padoridim^3 map) and /= normfft
__global__ void fr_window_real(const double * __restrict__ Rbig, int D, double * __restrict__ V, int O, double normfft)
{
	size_t n = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
	size_t N = (size_t)O * O * O;
	if (n >= N) return;
	int j = n % O;
	int i = (n / O) % O;
	int k = n / ((size_t)O * O);
	// logical index l = idx + FIRST_XMIPP_INDEX(O) ; source direct index = l - FIRST_XMIPP_INDEX(D)
	int fo = -(O / 2), fd = -(D / 2);
	size_t src = ((size_t)(k + fo - fd) * D + (i + fo - fd)) * D + (j + fo - fd);
	V[n] = Rbig[src] / normfft;
}

// softMaskOutsideMap: per-block partial sums (sum, sum_bg) over voxels with r >= radius
template <int BS>
__global__ void fr_mask_sums(const double * __restrict__ V, int O, const unsigned char * __restrict__ cls,
		const double * __restrict__ rc, double * __restrict__ part)
{
	__shared__ double s1[BS], s2[BS];
	size_t N = (size_t)O * O * O;
	double a = 0., b = 0.;
	int fo = -(O / 2);
	for (size_t n = blockIdx.x * (size_t)BS + threadIdx.x; n < N; n += (size_t)gridDim.x * BS)
	{
		int j = n % O + fo;
		int i = (n / O) % O + fo;
		int k = n / ((size_t)O * O) + fo;
		int r2 = k * k + i * i + j * j;
		unsigned char c = cls[r2];
		if (c == 1) { a += 1.; b += V[n]; }
		else if (c == 2) { a += rc[r2]; b = __dadd_rn(b, __dmul_rn(rc[r2], V[n])); }
	}
	s1[threadIdx.x] = a; s2[threadIdx.x] = b;
	__syncthreads();
	for (int s = BS / 2; s > 0; s >>= 1)
	{
		if (threadIdx.x < s) { s1[threadIdx.x] += s1[threadIdx.x + s]; s2[threadIdx.x] += s2[threadIdx.x + s]; }
		__syncthreads();
	}
	if (threadIdx.x == 0) { part[2 * blockIdx.x] = s1[0]; part[2 * blockIdx.x + 1] = s2[0]; }
}

// softMaskOutsideMap apply + griddingCorrect
__global__ void fr_mask_apply_gridcorr(double * __restrict__ V, int O, const unsigned char * __restrict__ cls,
		const double * __restrict__ rc, double sum_bg, const double * __restrict__ gc)
{
	size_t n = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
	size_t N = (size_t)O * O * O;
	if (n >= N) return;
	int fo = -(O / 2);
	int j = n % O + fo;
	int i = (n / O) % O + fo;
	int k = n / ((size_t)O * O) + fo;
	int r2 = k * k + i * i + j * j;
	double v = V[n];
	unsigned char c = cls[r2];
	if (c == 1) v = sum_bg;
	else if (c == 2) v = __dadd_rn(__dmul_rn(1 - rc[r2], v), __dmul_rn(rc[r2], sum_bg));
	if (r2 > 0) v /= gc[r2];
	V[n] = v;
}

template <typename T>
struct FRBuf
{
	T *p = NULL;
	bool alloc(size_t n) { return cudaMalloc((void**)&p, n * sizeof(T)) == cudaSuccess; }
	~FRBuf() { if (p) cudaFree(p); }
};

struct FRPlan
{
	cufftHandle h = 0;
	~FRPlan() { if (h) cufftDestroy(h); }
};

} // namespace FastRecon

static bool fastCudaReconstructImpl(BackProjector &bp, MultidimArray<RFLOAT> &vol_out, int max_iter_preweight, bool do_map,
		const MultidimArray<RFLOAT> &tau2, RFLOAT tau2_fudge, RFLOAT normalise, int minres_map, int device_id)
{
	using namespace FastRecon;
	if (sizeof(RFLOAT) != sizeof(double)) { if (fastVerbose()) std::cerr << " fastCudaReconstruct: unsupported (check 1)" << std::endl; return false; }
	if (bp.ref_dim != 3) { if (fastVerbose()) std::cerr << " fastCudaReconstruct: unsupported (check 2)" << std::endl; return false; }
	const bool skip = (bp.skip_gridding || max_iter_preweight <= 0);
	if (!(bp.interpolator == TRILINEAR || (bp.interpolator == NEAREST_NEIGHBOUR && bp.r_min_nn > 0))) { if (fastVerbose()) std::cerr << " fastCudaReconstruct: unsupported (check 4)" << std::endl; return false; }
	const int P = bp.pad_size;
	if (ZSIZE(bp.data) != P || YSIZE(bp.data) != P || XSIZE(bp.data) != P / 2 + 1) { if (fastVerbose()) std::cerr << " fastCudaReconstruct: unsupported (check 5)" << std::endl; return false; }
	if (!bp.weight.sameShape(bp.data)) { if (fastVerbose()) std::cerr << " fastCudaReconstruct: unsupported (check 6)" << std::endl; return false; }
	if (STARTINGX(bp.data) != 0) { if (fastVerbose()) std::cerr << " fastCudaReconstruct: unsupported (check 7)" << std::endl; return false; }
	const int O = bp.ori_size;
	int D = ROUND(bp.padding_factor * O);
	D += D % 2;
	if (O % 2 != 0) { if (fastVerbose()) std::cerr << " fastCudaReconstruct: unsupported (check 8)" << std::endl; return false; }
	if (device_id >= 0) FR_CHECK(cudaSetDevice(device_id));
	auto frt0 = std::chrono::steady_clock::now();
	auto frlap = [&](const char *what) { if (fastVerbose()) { cudaDeviceSynchronize(); std::cout << "   [reconstruct " << what << " " << std::chrono::duration<double>(std::chrono::steady_clock::now() - frt0).count() << " s]" << std::endl; } };

	const int Z = P, Y = P, X = P / 2 + 1;
	const size_t NF = (size_t)Z * Y * X;
	const size_t NR = (size_t)P * P * P;
	const int max_r2 = ROUND(bp.r_max * bp.padding_factor) * ROUND(bp.r_max * bp.padding_factor);
	const RFLOAT oversampling_correction = bp.padding_factor * bp.padding_factor * bp.padding_factor;

	// ---- host tables (same expressions as the CPU code)
	std::vector<int> map_mode(std::max(max_r2, 1), 0);
	std::vector<double> map_val(std::max(max_r2, 1), 0.);
	if (do_map)
	{
		for (int r2 = 0; r2 < max_r2; r2++)
		{
			int ires = ROUND(sqrt((RFLOAT)r2) / bp.padding_factor);
			if (ires >= XSIZE(tau2)) return false;
			if (!(ires >= minres_map)) { map_mode[r2] = 0; continue; }
			RFLOAT t = DIRECT_A1D_ELEM(tau2, ires);
			if (t > 0.)
			{
				map_mode[r2] = 1;
				map_val[r2] = 1. / (oversampling_correction * tau2_fudge * t);
			}
			else if (t < 1e-20)
				map_mode[r2] = 2;
			else
				REPORT_ERROR("ERROR BackProjector::reconstruct: Negative or zero values encountered for tau2 spectrum!");
		}
	}
	int padhdim = P / 2;
	int kmax = std::max(padhdim, P - padhdim);
	int nblob = 3 * kmax * kmax + 1;
	std::vector<double> blob(nblob);
	RFLOAT normftblob = bp.tab_ftblob(0.);
	for (int r2 = 0; r2 < nblob; r2++)
	{
		RFLOAT rval = sqrt((RFLOAT)r2) / (bp.ori_size * bp.padding_factor);
		blob[r2] = (bp.tab_ftblob(rval) / normftblob);
	}
	int ho = O / 2;
	int nr2o = 3 * ho * ho + 1;
	std::vector<unsigned char> mcls(nr2o, 0);
	std::vector<double> mrc(nr2o, 0.), gcorr(nr2o, 1.);
	{
		RFLOAT radius = (RFLOAT)O / 2.;   // softMaskOutsideMap(Mout) defaults: radius = XSIZE/2, cosine_width = 3
		RFLOAT cosine_width = 3.;
		RFLOAT radius_p = radius + cosine_width;
		for (int r2 = 0; r2 < nr2o; r2++)
		{
			RFLOAT r = sqrt((RFLOAT)r2);
			if (r < radius) mcls[r2] = 0;
			else if (r > radius_p) mcls[r2] = 1;
			else { mcls[r2] = 2; mrc[r2] = 0.5 + 0.5 * cos(PI * (radius_p - r) / cosine_width); }
			if (r > 0.)
			{
				RFLOAT rval = r / (bp.ori_size * bp.padding_factor);
				RFLOAT sinc = sin(PI * rval) / (PI * rval);
				gcorr[r2] = (bp.interpolator == NEAREST_NEIGHBOUR && bp.r_min_nn == 0) ? sinc : sinc * sinc;
			}
		}
	}
	RFLOAT normfft = (bp.data_dim == 3) ? (RFLOAT)(bp.padding_factor * bp.padding_factor * bp.padding_factor)
	                                     : (RFLOAT)(bp.padding_factor * bp.padding_factor * bp.padding_factor * bp.ori_size);

	// ---- device buffers
	cudaStream_t st = 0;
	FRBuf<double> d_wc, d_Fw, d_Fnw, d_R, d_tab, d_mapval, d_mrc, d_gc, d_part;
	FRBuf<double2> d_dc, d_Fd, d_Fc;
	FRBuf<int> d_mapmode;
	FRBuf<unsigned char> d_mcls;
	size_t ncent = NZYXSIZE(bp.data);
	if (!d_wc.alloc(ncent) || !d_dc.alloc(ncent) || !d_Fw.alloc(NF) || !d_Fnw.alloc(NF) || !d_Fd.alloc(NF) ||
	    !d_Fc.alloc(NF) || !d_R.alloc(NR) || !d_tab.alloc(nblob) || !d_mapval.alloc(map_val.size()) ||
	    !d_mapmode.alloc(map_mode.size()) || !d_mrc.alloc(nr2o) || !d_gc.alloc(nr2o) || !d_mcls.alloc(nr2o))
	{
		cudaGetLastError();
		return false;
	}
	FR_CHECK(cudaMemcpy(d_wc.p, MULTIDIM_ARRAY(bp.weight), ncent * sizeof(double), cudaMemcpyHostToDevice));
	FR_CHECK(cudaMemcpy(d_dc.p, MULTIDIM_ARRAY(bp.data), ncent * sizeof(double2), cudaMemcpyHostToDevice));
	FR_CHECK(cudaMemcpy(d_tab.p, blob.data(), nblob * sizeof(double), cudaMemcpyHostToDevice));
	FR_CHECK(cudaMemcpy(d_mapval.p, map_val.data(), map_val.size() * sizeof(double), cudaMemcpyHostToDevice));
	FR_CHECK(cudaMemcpy(d_mapmode.p, map_mode.data(), map_mode.size() * sizeof(int), cudaMemcpyHostToDevice));
	FR_CHECK(cudaMemcpy(d_mrc.p, mrc.data(), nr2o * sizeof(double), cudaMemcpyHostToDevice));
	FR_CHECK(cudaMemcpy(d_gc.p, gcorr.data(), nr2o * sizeof(double), cudaMemcpyHostToDevice));
	FR_CHECK(cudaMemcpy(d_mcls.p, mcls.data(), nr2o, cudaMemcpyHostToDevice));

	frlap("tables+alloc+upload");
	const int BS = 256;
	unsigned gF = (unsigned)((NF + BS - 1) / BS), gR = (unsigned)((NR + BS - 1) / BS);
	fr_init<<<gF, BS, 0, st>>>(d_wc.p, d_dc.p, ZSIZE(bp.data), YSIZE(bp.data), XSIZE(bp.data),
			STARTINGZ(bp.data), STARTINGY(bp.data), d_Fw.p, d_Fnw.p, d_Fd.p, Z, Y, X, max_r2,
			do_map ? 1 : 0, d_mapmode.p, d_mapval.p, (double)normalise, skip ? 0 : 1);
	FR_CHECK(cudaGetLastError());
	if (skip)
	{
		// radial average of the weights (per-shell sums on the GPU; only the summation order differs from the CPU code)
		const int rmax = bp.r_max;
		const int round_max_r2 = ROUND(bp.r_max * bp.padding_factor * bp.r_max * bp.padding_factor);
		std::vector<double> radavg(rmax, 0.), counter(rmax, 0.);
		{
			FRBuf<double> d_ra; FRBuf<int> d_bad;
			if (!d_ra.alloc(2 * rmax) || !d_bad.alloc(1)) { cudaGetLastError(); return false; }
			FR_CHECK(cudaMemset(d_ra.p, 0, 2 * rmax * sizeof(double)));
			FR_CHECK(cudaMemset(d_bad.p, 0, sizeof(int)));
			fr_radavg<<<gF, BS, 0, st>>>(d_Fw.p, Z, Y, X, round_max_r2, (double)bp.padding_factor, rmax, d_ra.p, d_ra.p + rmax, d_bad.p);
			int bad = 0;
			FR_CHECK(cudaMemcpy(&bad, d_bad.p, sizeof(int), cudaMemcpyDeviceToHost));
			if (bad) REPORT_ERROR("BUG: ires >=XSIZE(radavg_weight) ");
			FR_CHECK(cudaMemcpy(radavg.data(), d_ra.p, rmax * sizeof(double), cudaMemcpyDeviceToHost));
			FR_CHECK(cudaMemcpy(counter.data(), d_ra.p + rmax, rmax * sizeof(double), cudaMemcpyDeviceToHost));
		}
		for (int i = 0; i < rmax; i++)
		{
			if (counter[i] > 0. || radavg[i] > 0.)
				radavg[i] /= 1000. * counter[i];
			else
				REPORT_ERROR("BUG: zeros in counter or radavg_weight!");
		}
		FRBuf<double> d_rad;
		if (!d_rad.alloc(rmax)) { cudaGetLastError(); return false; }
		FR_CHECK(cudaMemcpy(d_rad.p, radavg.data(), rmax * sizeof(double), cudaMemcpyHostToDevice));
		fr_skip_divide<<<gF, BS, 0, st>>>(d_Fd.p, d_Fw.p, d_rad.p, Z, Y, X, rmax, (double)bp.padding_factor);
		FR_CHECK(cudaGetLastError());
		FR_CHECK(cudaDeviceSynchronize());
	}
	else
	{
		FRPlan pinv, pfwd;
		FR_CUFFT(cufftPlan3d(&pinv.h, P, P, P, CUFFT_Z2D));
		FR_CUFFT(cufftPlan3d(&pfwd.h, P, P, P, CUFFT_D2Z));
		double size = (double)NR;
		for (int iter = 0; iter < max_iter_preweight; iter++)
		{
			fr_conv_init<<<gF, BS, 0, st>>>(d_Fw.p, d_Fnw.p, d_Fc.p, NF);
			FR_CUFFT(cufftExecZ2D(pinv.h, (cufftDoubleComplex*)d_Fc.p, d_R.p));
			fr_blob_mul<<<gR, BS, 0, st>>>(d_R.p, P, d_tab.p);
			FR_CUFFT(cufftExecD2Z(pfwd.h, d_R.p, (cufftDoubleComplex*)d_Fc.p));
			fr_update<<<gF, BS, 0, st>>>(d_Fc.p, d_Fnw.p, Z, Y, X, max_r2, size);
		}
		FR_CHECK(cudaGetLastError());
	}
	frlap("init+weights");
	// free what is no longer needed before the big padoridim transform
	cudaFree(d_Fw.p); d_Fw.p = NULL;
	cudaFree(d_Fc.p); d_Fc.p = NULL;
	cudaFree(d_R.p); d_R.p = NULL;
	cudaFree(d_wc.p); d_wc.p = NULL;
	cudaFree(d_dc.p); d_dc.p = NULL;

	const int DX = D / 2 + 1;
	const size_t NG = (size_t)D * D * DX;
	const size_t NB = (size_t)D * D * D;
	const size_t NO = (size_t)O * O * O;
	FRBuf<double2> d_G;
	FRBuf<double> d_Rb, d_V;
	if (!d_G.alloc(NG) || !d_Rb.alloc(NB) || !d_V.alloc(NO)) { cudaGetLastError(); return false; }
	FR_CHECK(cudaMemsetAsync(d_G.p, 0, NG * sizeof(double2), st));
	fr_window_up<<<gF, BS, 0, st>>>(d_Fd.p, d_Fnw.p, skip ? 0 : 1, Z, Y, X, d_G.p, D);
	FR_CHECK(cudaGetLastError());
	cudaFree(d_Fd.p); d_Fd.p = NULL;
	cudaFree(d_Fnw.p); d_Fnw.p = NULL;
	frlap("window-up");
	{
		FRPlan pbig;
		FR_CUFFT(cufftPlan3d(&pbig.h, D, D, D, CUFFT_Z2D));
		frlap("big plan");
		FR_CUFFT(cufftExecZ2D(pbig.h, (cufftDoubleComplex*)d_G.p, d_Rb.p));
	}
	frlap("big fft");
	unsigned gO = (unsigned)((NO + BS - 1) / BS);
	fr_window_real<<<gO, BS, 0, st>>>(d_Rb.p, D, d_V.p, O, (double)normfft);
	const int NBLK = 1024;
	if (!d_part.alloc(2 * NBLK)) { cudaGetLastError(); return false; }
	fr_mask_sums<256><<<NBLK, 256, 0, st>>>(d_V.p, O, d_mcls.p, d_mrc.p, d_part.p);
	std::vector<double> part(2 * NBLK);
	FR_CHECK(cudaMemcpy(part.data(), d_part.p, 2 * NBLK * sizeof(double), cudaMemcpyDeviceToHost));
	double sum = 0., sum_bg = 0.;
	for (int b = 0; b < NBLK; b++) { sum += part[2 * b]; sum_bg += part[2 * b + 1]; }
	sum_bg /= sum;
	fr_mask_apply_gridcorr<<<gO, BS, 0, st>>>(d_V.p, O, d_mcls.p, d_mrc.p, sum_bg, d_gc.p);
	FR_CHECK(cudaGetLastError());

	frlap("mask+gridcorr");
	vol_out.clear();
	vol_out.resize(O, O, O);
	vol_out.setXmippOrigin();
	FR_CHECK(cudaMemcpy(MULTIDIM_ARRAY(vol_out), d_V.p, NO * sizeof(double), cudaMemcpyDeviceToHost));

	frlap("download");
	// Side effects of the CPU reconstruct (gridding branch only) on the BackProjector arrays: data /= normalise; weight = 1 inside max_r2
	if (skip) return true;
	#pragma omp parallel for
	for (long int n = 0; n < (long int)NZYXSIZE(bp.data); n++)
		DIRECT_MULTIDIM_ELEM(bp.data, n) /= normalise;
	FOR_ALL_ELEMENTS_IN_ARRAY3D(bp.weight)
	{
		if (k * k + i * i + j * j < max_r2)
			A3D_ELEM(bp.weight, k, i, j) = 1.;
		else
			A3D_ELEM(bp.weight, k, i, j) = 0.;
	}
	return true;
}

bool fastCudaReconstructBP(BackProjector &bp, MultidimArray<double> &vol_out, int max_iter_preweight, bool do_map,
		const MultidimArray<double> &tau2, double tau2_fudge, double normalise, int minres_map, int device_id)
{
	int prev = -1;
	cudaGetDevice(&prev);
	bool ok = fastCudaReconstructImpl(bp, vol_out, max_iter_preweight, do_map, tau2, tau2_fudge, normalise, minres_map, device_id);
	if (prev >= 0) cudaSetDevice(prev);
	return ok;
}

// ============================================================================================
// relion_refine_fast: solvent-corrected FSC (the leader's part of
// MlOptimiserMpi::reconstructUnregularisedMapAndCalculateSolventCorrectedFSC) with GPU FFTs.
// Phase randomisation uses RELION's RandomStream in the original element order (generated on the host).
// ============================================================================================
namespace FastRecon
{
__global__ void fsc_mul(double * __restrict__ a, const double * __restrict__ m, size_t n)
{
	size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
	if (i < n) a[i] = __dmul_rn(a[i], m[i]);
}
__global__ void fsc_norm(double2 * __restrict__ F, size_t n, double size)
{
	size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
	if (i < n) F[i] = cdivScalar(F[i], size);
}
// getFSC shell sums: num, den1, den2 (index = ROUND(sqrt(r2)), only idx < X)
__global__ void fsc_shells(const double2 * __restrict__ F1, const double2 * __restrict__ F2, int Z, int Y, int X, double *num, double *d1, double *d2)
{
	size_t n = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
	size_t N = (size_t)Z * Y * X;
	if (n >= N) return;
	int j = n % X, i = (n / X) % Y, k = n / ((size_t)X * Y);
	int kp = fftwIdx(k, X, Z), ip = fftwIdx(i, X, Y), jp = j;
	double r = sqrt((double)(kp * kp + ip * ip + jp * jp));
	int idx = (r > 0) ? (int)(r + 0.5) : (int)(r - 0.5);
	if (idx >= X) return;
	double2 a = F1[n], b = F2[n];
	double num_ = __dsub_rn(__dmul_rn(a.x, b.x), __dmul_rn(-a.y, b.y));
	double aa = sqrt(__dadd_rn(__dmul_rn(a.x, a.x), __dmul_rn(a.y, a.y)));
	double bb = sqrt(__dadd_rn(__dmul_rn(b.x, b.x), __dmul_rn(b.y, b.y)));
	atomicAdd(&num[idx], num_);
	atomicAdd(&d1[idx], __dmul_rn(aa, aa));
	atomicAdd(&d2[idx], __dmul_rn(bb, bb));
}
// randomizePhasesBeyond: elements with r2 >= index2 get |F| (cos phi, sin phi); phases[] in loop order
__global__ void fsc_randomise(double2 * __restrict__ F, int Z, int Y, int X, int index2, const long * __restrict__ slot, const float * __restrict__ phases)
{
	size_t n = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
	size_t N = (size_t)Z * Y * X;
	if (n >= N) return;
	long s = slot[n];
	if (s < 0) return;
	double2 v = F[n];
	double mag = sqrt(__dadd_rn(__dmul_rn(v.x, v.x), __dmul_rn(v.y, v.y)));
	double ph = (double)phases[s];
	F[n] = make_double2(__dmul_rn(mag, cos(ph)), __dmul_rn(mag, sin(ph)));
}
} // namespace FastRecon

// Returns false if not possible (caller then uses the CPU code). On success fsc_out holds the curve that the leader would
// have stored in mymodel.fsc_halves_class (before zeroing beyond current_size).
bool fastCudaSolventCorrectedFSC(const FileName &fn1, const FileName &fn2, const FileName &fn_mask, unsigned long random_seed, int iter,
		RFLOAT pixel_size, bool verbose, MultidimArray<RFLOAT> &fsc_out, int device_id)
{
	using namespace FastRecon;
	int prev = -1;
	cudaGetDevice(&prev);
	if (device_id >= 0 && cudaSetDevice(device_id) != cudaSuccess) return false;
	Image<RFLOAT> I1, I2, Im;
	I1.read(fn1); I2.read(fn2); Im.read(fn_mask);
	const int Nz = ZSIZE(I1()), Ny = YSIZE(I1()), Nx = XSIZE(I1());
	if (Nz < 2 || !I1().sameShape(I2()) || !I1().sameShape(Im())) { if (prev >= 0) cudaSetDevice(prev); return false; }
	const int Z = Nz, Y = Ny, X = Nx / 2 + 1;
	const size_t NR = (size_t)Nz * Ny * Nx, NF = (size_t)Z * Y * X;
	const double size = (double)NR;
	bool ok = true;
	FRBuf<double> dR1, dR2, dM, dS;
	FRBuf<double2> dF1, dF2;
	if (!dR1.alloc(NR) || !dR2.alloc(NR) || !dM.alloc(NR) || !dF1.alloc(NF) || !dF2.alloc(NF) || !dS.alloc(3 * X))
	{ cudaGetLastError(); if (prev >= 0) cudaSetDevice(prev); return false; }
	FRPlan pf, pb;
	if (cufftPlan3d(&pf.h, Nz, Ny, Nx, CUFFT_D2Z) != CUFFT_SUCCESS || cufftPlan3d(&pb.h, Nz, Ny, Nx, CUFFT_Z2D) != CUFFT_SUCCESS)
	{ if (prev >= 0) cudaSetDevice(prev); return false; }
	const int BS = 256;
	const unsigned gR = (unsigned)((NR + BS - 1) / BS), gF = (unsigned)((NF + BS - 1) / BS);
	auto fwd = [&](double *R, double2 *F) {
		ok = ok && (cufftExecD2Z(pf.h, R, (cufftDoubleComplex*)F) == CUFFT_SUCCESS);
		fsc_norm<<<gF, BS>>>(F, NF, size);
	};
	auto shells = [&](MultidimArray<RFLOAT> &fsc) {
		cudaMemset(dS.p, 0, 3 * X * sizeof(double));
		fsc_shells<<<gF, BS>>>(dF1.p, dF2.p, Z, Y, X, dS.p, dS.p + X, dS.p + 2 * X);
		std::vector<double> h(3 * X);
		cudaMemcpy(h.data(), dS.p, 3 * X * sizeof(double), cudaMemcpyDeviceToHost);
		fsc.initZeros(X);
		for (int i = 0; i < X; i++) DIRECT_A1D_ELEM(fsc, i) = h[i] / sqrt(h[X + i] * h[2 * X + i]);
	};
	MultidimArray<RFLOAT> fsc_unmasked, fsc_masked, fsc_random_masked, fsc_true;
	cudaMemcpy(dR1.p, MULTIDIM_ARRAY(I1()), NR * sizeof(double), cudaMemcpyHostToDevice);
	cudaMemcpy(dR2.p, MULTIDIM_ARRAY(I2()), NR * sizeof(double), cudaMemcpyHostToDevice);
	cudaMemcpy(dM.p, MULTIDIM_ARRAY(Im()), NR * sizeof(double), cudaMemcpyHostToDevice);
	// unmasked FSC
	fwd(dR1.p, dF1.p); fwd(dR2.p, dF2.p); shells(fsc_unmasked);
	// masked FSC
	fsc_mul<<<gR, BS>>>(dR1.p, dM.p, NR); fsc_mul<<<gR, BS>>>(dR2.p, dM.p, NR);
	fwd(dR1.p, dF1.p); fwd(dR2.p, dF2.p); shells(fsc_masked);
	int randomize_at = -1;
	FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(fsc_unmasked)
	{
		if (i > 0 && DIRECT_A1D_ELEM(fsc_unmasked, i) < 0.8)
		{
			randomize_at = i;
			break;
		}
	}
	if (randomize_at > 0)
	{
		if (verbose)
		{
			std::cout.width(35); std::cout << std::left << "  + randomize phases beyond: "; std::cout << Nx * pixel_size / randomize_at << " Angstroms" << std::endl;
		}
		// phases in the element order of randomizePhasesBeyond, map 1 then map 2 (same RandomStream)
		RandomStream rng(random_seed, RANDOM_PHASES, iter);
		const int index2 = randomize_at * randomize_at;
		std::vector<long> slot(NF, -1);
		long nsel = 0;
		{
			size_t n = 0;
			for (long int k = 0; k < Z; k++)
			{
				long int kp = (k < X) ? k : k - Z;
				for (long int i = 0; i < Y; i++)
				{
					long int ip = (i < X) ? i : i - Y;
					for (long int jp = 0; jp < X; jp++, n++)
						if (kp*kp + ip*ip + jp*jp >= index2) slot[n] = nsel++;
				}
			}
		}
		std::vector<float> ph1(nsel), ph2(nsel);
		for (long q = 0; q < nsel; q++) ph1[q] = rng.unif(0., 2.*PI);
		for (long q = 0; q < nsel; q++) ph2[q] = rng.unif(0., 2.*PI);
		FRBuf<long> dSlot; FRBuf<float> dPh;
		if (!dSlot.alloc(NF) || !dPh.alloc(std::max(1L, nsel))) { cudaGetLastError(); if (prev >= 0) cudaSetDevice(prev); return false; }
		cudaMemcpy(dSlot.p, slot.data(), NF * sizeof(long), cudaMemcpyHostToDevice);
		// re-read maps (as the CPU code does), randomise, mask, FSC
		cudaMemcpy(dR1.p, MULTIDIM_ARRAY(I1()), NR * sizeof(double), cudaMemcpyHostToDevice);
		cudaMemcpy(dR2.p, MULTIDIM_ARRAY(I2()), NR * sizeof(double), cudaMemcpyHostToDevice);
		double *Rs[2] = {dR1.p, dR2.p};
		double2 *Fs[2] = {dF1.p, dF2.p};
		std::vector<float> *phs[2] = {&ph1, &ph2};
		for (int m = 0; m < 2; m++)
		{
			fwd(Rs[m], Fs[m]);
			cudaMemcpy(dPh.p, phs[m]->data(), nsel * sizeof(float), cudaMemcpyHostToDevice);
			fsc_randomise<<<gF, BS>>>(Fs[m], Z, Y, X, index2, dSlot.p, dPh.p);
			ok = ok && (cufftExecZ2D(pb.h, (cufftDoubleComplex*)Fs[m], Rs[m]) == CUFFT_SUCCESS);
			fsc_mul<<<gR, BS>>>(Rs[m], dM.p, NR);
		}
		fwd(dR1.p, dF1.p); fwd(dR2.p, dF2.p); shells(fsc_random_masked);
		fsc_true.resize(fsc_masked);
		FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(fsc_true)
		{
			if (i < randomize_at + 2)
			{
				DIRECT_A1D_ELEM(fsc_true, i) = DIRECT_A1D_ELEM(fsc_masked, i);
			}
			else
			{
				RFLOAT fsct = DIRECT_A1D_ELEM(fsc_masked, i);
				RFLOAT fscn = DIRECT_A1D_ELEM(fsc_random_masked, i);
				if (fscn > fsct)
					DIRECT_A1D_ELEM(fsc_true, i) = 0.;
				else
					DIRECT_A1D_ELEM(fsc_true, i) = (fsct - fscn) / (1. - fscn);
			}
		}
		fsc_out = fsc_true;
	}
	else
	{
		std::cerr << " WARNING: FSC curve between unmasked maps never drops below 0.8. Using unmasked FSC as FSC_true... "<<std::endl;
		std::cerr << " WARNING: This message should go away during the later stages of refinement!" << std::endl;
		fsc_out = fsc_unmasked;
	}
	if (cudaGetLastError() != cudaSuccess) ok = false;
	if (prev >= 0) cudaSetDevice(prev);
	return ok;
}

#endif
