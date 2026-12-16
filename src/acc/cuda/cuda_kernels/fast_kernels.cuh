#ifndef CUDA_FAST_KERNELS_CUH_
#define CUDA_FAST_KERNELS_CUH_
/*
 * Kernels for the batched ("fast") expectation step used by relion_refine_fast.
 *
 * Notation (per particle b, orientation o, translation t, compact Fourier pixel p):
 *   diff2(o,t) = A(o) + Bconst - C(o,t)
 *   A(o)   = sum_p a_p |P_p(o)|^2              with a_p = M_p s^2 CTF_p^2 / 2
 *   C(o,t) = sum_p Re( P_p(o) conj(Y_p(t)) )   with Y_p(t) = M_p s CTF_p T_p(t) X_p
 * which is algebraically identical to RELION's sum_p M_p/2 |s CTF_p P_p(o) - T_p(t) X_p|^2.
 * A and C are evaluated with (TF32 tensor-core) GEMMs against a bank of reference projections.
 */

#include <cuda_runtime.h>
#include <float.h>
#include <climits>
#include "src/acc/acc_projector.h"
#include "src/acc/acc_projectorkernel_impl.h"
#include "src/acc/cuda/cuda_settings.h"

#define FAST_BLOCK 256

namespace FastKernels
{

// Projection parameters for a complex (float2) 3D texture holding a reference; identical interpolation
// (hardware trilinear) and conventions as AccProjectorKernel::project3Dmodel, one fetch per sample.
struct FastProj
{
	cudaTextureObject_t tex;
	int maxR2_padded, mdlInitY, mdlInitZ;
	float pad;
};

__device__ __forceinline__ void fastProject(const FastProj &pj, int x, int y, const XFLOAT *e, XFLOAT &re, XFLOAT &im)
{
	XFLOAT xp = (e[0] * x + e[1] * y ) * pj.pad;
	XFLOAT yp = (e[3] * x + e[4] * y ) * pj.pad;
	XFLOAT zp = (e[6] * x + e[7] * y ) * pj.pad;
	int r2 = xp*xp + yp*yp + zp*zp;
	if (r2 <= pj.maxR2_padded)
	{
		bool inv = xp < 0;
		if (inv) { xp = -xp; yp = -yp; zp = -zp; }
		yp -= pj.mdlInitY;
		zp -= pj.mdlInitZ;
		float2 v = tex3D<float2>(pj.tex, xp + (XFLOAT)0.5, yp + (XFLOAT)0.5, zp + (XFLOAT)0.5);
		re = v.x;
		im = inv ? -v.y : v.y;
	}
	else
	{
		re = (XFLOAT)0;
		im = (XFLOAT)0;
	}
}

// Order-preserving float <-> uint mapping (for atomicMin/Max on floats of any sign)
__device__ __forceinline__ unsigned int floatToOrdered(float f)
{
	unsigned int u = __float_as_uint(f);
	return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float orderedToFloat(unsigned int u)
{
	return __uint_as_float((u & 0x80000000u) ? (u & 0x7fffffffu) : ~u);
}

// --------------------------------------------------------------------------------------------
// Projection bank: for every orientation o and compact pixel p, P_p(o) (split real/imag, K=ldk
// floats per orientation: [re(0..npix-1), im(0..npix-1), zero padding]) and |P_p(o)|^2.
// --------------------------------------------------------------------------------------------
__global__ void make_projection_bank(
		FastProj projector,
		const XFLOAT * __restrict__ eulers,  // 9 per orientation
		const int * __restrict__ px,
		const int * __restrict__ py,
		int npix, int ldk, int ldp2,
		float * __restrict__ bankC,          // [o*ldk + p]
		float * __restrict__ bankA,          // [o*ldp2 + p]
		long nor_total)
{
	// One block sweeps the whole central slice of one orientation: neighbouring threads sample neighbouring
	// points of the same plane through the 3D texture (good texture-cache locality).
	__shared__ XFLOAT e[9];
	int pend = max(npix, max(ldk - 2*npix, ldp2));
	for (long o = blockIdx.x; o < nor_total; o += gridDim.x)
	{
		__syncthreads();
		if (threadIdx.x < 9) e[threadIdx.x] = eulers[(size_t)o * 9 + threadIdx.x];
		__syncthreads();
		float *bC = bankC + (size_t)o*ldk;
		float *bA = bankA + (size_t)o*ldp2;
		for (int p = threadIdx.x; p < pend; p += blockDim.x)
		{
			if (p < npix)
			{
				XFLOAT re, im;
				fastProject(projector, px[p], py[p], e, re, im);
				bC[p] = re;
				bC[npix + p] = im;
				bA[p] = re*re + im*im;
			}
			if (p < ldk - 2*npix)
				bC[2*npix + p] = 0.f;
			if (p >= npix && p < ldp2)
				bA[p] = 0.f;
		}
	}
}

// --------------------------------------------------------------------------------------------
// Y matrix: for particle b, translation t: column (b*nt + t) of length ldk:
//   Y_p = f_p * T_p(t) X_p, with f_p = M_p s CTF_p, T_p(t) = exp(i (x tx + y ty))
// --------------------------------------------------------------------------------------------
__global__ void build_Y(
		const float * __restrict__ X,    // per particle: [re(0..npix-1), im(0..npix-1)]
		const float * __restrict__ F,    // per particle: [npix]
		const int * __restrict__ px,
		const int * __restrict__ py,
		const float * __restrict__ tx,   // [t]
		const float * __restrict__ ty,
		int npix, int nt, int ldk,
		float * __restrict__ Y)
{
	int b = blockIdx.z;
	int t = blockIdx.y;
	int p = blockIdx.x * blockDim.x + threadIdx.x;
	size_t col = ((size_t)b*nt + t) * ldk;
	if (p < npix)
	{
		const float *Xb = X + (size_t)b * 2 * npix;
		float s, c;
		sincosf(px[p] * tx[t] + py[p] * ty[t], &s, &c);
		float xr = Xb[p], xi = Xb[npix + p], f = F[(size_t)b*npix + p];
		Y[col + p]        = f * (c * xr - s * xi);
		Y[col + npix + p] = f * (c * xi + s * xr);
	}
	if (p < ldk - 2*npix)
		Y[col + 2*npix + p] = 0.f;
}

// --------------------------------------------------------------------------------------------
// diff2 = Amat[o,b] + Bc[b] - D[o, b*nt+t]  (in place in D), per particle min over valid o
// D layout: column-major (no x (B*nt)), ld = ldo
// --------------------------------------------------------------------------------------------
__global__ void diff2_and_min(
		float * __restrict__ D, int ldo,
		const float * __restrict__ Amat,   // [b*ldo + o]
		const float * __restrict__ Bc,     // [b]
		int no, int nt,
		unsigned int * __restrict__ minOrd) // [b], ordered-float encoding, init to 0xffffffff
{
	int b = blockIdx.y;
	size_t n = (size_t)no * nt;
	float mymin = FLT_MAX;
	for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
	{
		int t = i / no;
		int o = i - (size_t)t * no;
		size_t idx = ((size_t)b*nt + t) * ldo + o;
		float d = Amat[(size_t)b*ldo + o] + Bc[b] - D[idx];
		D[idx] = d;
		mymin = fminf(mymin, d);
	}
	// block reduce
	__shared__ float s[FAST_BLOCK];
	s[threadIdx.x] = mymin;
	__syncthreads();
	for (int j = blockDim.x/2; j > 0; j >>= 1)
	{
		if (threadIdx.x < j) s[threadIdx.x] = fminf(s[threadIdx.x], s[threadIdx.x + j]);
		__syncthreads();
	}
	if (threadIdx.x == 0) atomicMin(&minOrd[b], floatToOrdered(s[0]));
}

// --------------------------------------------------------------------------------------------
// logw = logpdf[o] + pdfoff[b*nt+t] + min_b - diff2  (or -inf if zero prior), per particle max
// --------------------------------------------------------------------------------------------
__global__ void logweights_and_max(
		float * __restrict__ D, int ldo,
		const float * __restrict__ logpdf,       // [o] (log of orientation prior)
		const unsigned char * __restrict__ pdfzero, // [o]
		const float * __restrict__ pdfoff,       // [b*nt + t]
		const unsigned char * __restrict__ offzero, // [b*nt + t]
		const unsigned int * __restrict__ minOrd,
		int no, int nt,
		unsigned int * __restrict__ maxOrd)      // [b], init 0
{
	int b = blockIdx.y;
	size_t n = (size_t)no * nt;
	float mn = orderedToFloat(minOrd[b]);
	float mymax = -FLT_MAX;
	for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
	{
		int t = i / no;
		int o = i - (size_t)t * no;
		size_t idx = ((size_t)b*nt + t) * ldo + o;
		float d = D[idx];
		float lw;
		if (d < mn || pdfzero[o] || offzero[b*nt + t])
			lw = -INFINITY;
		else
		{
			lw = logpdf[o] + pdfoff[b*nt + t] + mn - d;
			mymax = fmaxf(mymax, lw);
		}
		D[idx] = lw;
	}
	__shared__ float s[FAST_BLOCK];
	s[threadIdx.x] = mymax;
	__syncthreads();
	for (int j = blockDim.x/2; j > 0; j >>= 1)
	{
		if (threadIdx.x < j) s[threadIdx.x] = fmaxf(s[threadIdx.x], s[threadIdx.x + j]);
		__syncthreads();
	}
	if (threadIdx.x == 0) atomicMax(&maxOrd[b], floatToOrdered(s[0]));
}

// --------------------------------------------------------------------------------------------
// w = exp(logw + 50 - max_b) (0 if exponent < -88), in place. Per particle: sum (double) and
// argmax (first occurrence in RELION hidden-index order).
// --------------------------------------------------------------------------------------------
__global__ void exp_sum_argmax(
		float * __restrict__ D, int ldo,
		const unsigned int * __restrict__ maxOrd,
		const int * __restrict__ ihid_orient,  // [o] -> RELION iorientclass
		int no, int nt,
		double * __restrict__ sumw,              // [b], init 0
		unsigned long long * __restrict__ argmax) // [b], init 0: (valuebits<<32) | (0xffffffff - ihidden)
{
	int b = blockIdx.y;
	size_t n = (size_t)no * nt;
	float add = 50.f - orderedToFloat(maxOrd[b]);
	double mysum = 0.;
	unsigned long long myarg = 0ull;
	for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
	{
		int t = i / no;
		int o = i - (size_t)t * no;
		size_t idx = ((size_t)b*nt + t) * ldo + o;
		float a = D[idx] + add;
		float w = (a < -88.f) ? 0.f : expf(a);
		D[idx] = w;
		mysum += w;
		if (w > 0.f)
		{
			unsigned int ih = (unsigned int)((size_t)ihid_orient[o] * nt + t);
			unsigned long long key = ((unsigned long long)__float_as_uint(w) << 32) | (unsigned long long)(0xffffffffu - ih);
			if (key > myarg) myarg = key;
		}
	}
	__shared__ double s[FAST_BLOCK];
	__shared__ unsigned long long sa[FAST_BLOCK];
	s[threadIdx.x] = mysum;
	sa[threadIdx.x] = myarg;
	__syncthreads();
	for (int j = blockDim.x/2; j > 0; j >>= 1)
	{
		if (threadIdx.x < j)
		{
			s[threadIdx.x] += s[threadIdx.x + j];
			if (sa[threadIdx.x + j] > sa[threadIdx.x]) sa[threadIdx.x] = sa[threadIdx.x + j];
		}
		__syncthreads();
	}
	if (threadIdx.x == 0)
	{
		atomicAdd(&sumw[b], s[0]);
		atomicMax(&argmax[b], sa[0]);
	}
}

// --------------------------------------------------------------------------------------------
// Radix-select of the significance threshold (exact, no sorting).
// RELION: sort positive weights ascending, inclusive cumulative sum c_i; thresholdIdx = number of
// elements with c_i <= thr; significant_weight = sorted[thresholdIdx].
// Equivalent: v* = min{ v : sum_{w <= v} w > thr }. Positive floats are monotonic as uint32.
// We find v* bit-field by bit-field: pass 0 bits [30..20] (11), pass 1 bits [19..10], pass 2 [9..0].
// hist layout per particle: nbins doubles (sum) + nbins uints (count)
// --------------------------------------------------------------------------------------------
__global__ void threshold_hist(
		const float * __restrict__ D, int ldo,
		int no, int nt,
		const unsigned int * __restrict__ prefix,   // [b] bits fixed so far
		const unsigned int prefix_mask,              // which high bits are fixed
		int shift, int nbins,
		double * __restrict__ hsum,                  // [b*nbins + k]
		unsigned int * __restrict__ hcnt)
{
	extern __shared__ unsigned char smem[];
	double *ss = (double*)smem;
	unsigned int *sc = (unsigned int*)(ss + nbins);
	int b = blockIdx.y;
	for (int k = threadIdx.x; k < nbins; k += blockDim.x) { ss[k] = 0.; sc[k] = 0u; }
	__syncthreads();
	unsigned int pf = prefix[b];
	size_t n = (size_t)no * nt;
	for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
	{
		int t = i / no;
		int o = i - (size_t)t * no;
		float w = D[((size_t)b*nt + t) * ldo + o];
		if (w > 0.f)
		{
			unsigned int u = __float_as_uint(w);
			if ((u & prefix_mask) == pf)
			{
				int k = (u >> shift) & (nbins - 1);
				atomicAdd(&ss[k], (double)w);
				atomicAdd(&sc[k], 1u);
			}
		}
	}
	__syncthreads();
	for (int k = threadIdx.x; k < nbins; k += blockDim.x)
	{
		if (sc[k])
		{
			atomicAdd(&hsum[(size_t)b*nbins + k], ss[k]);
			atomicAdd(&hcnt[(size_t)b*nbins + k], sc[k]);
		}
	}
}

// One thread per particle: scan the histogram ascending and find the bin where the cumulative sum
// exceeds the remaining threshold. Updates prefix and the remaining threshold (cumulative sum below).
__global__ void threshold_select(
		const double * __restrict__ hsum, const unsigned int * __restrict__ hcnt,
		int nbins, int shift, int B,
		unsigned int * __restrict__ prefix,
		double * __restrict__ below,       // [b] sum of all weights strictly below current prefix range
		const double * __restrict__ thr)   // [b]
{
	int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= B) return;
	double c = below[b];
	double target = thr[b];
	int sel = -1, last = -1;
	for (int k = 0; k < nbins; k++)
	{
		double hs = hsum[(size_t)b*nbins + k];
		if (hcnt[(size_t)b*nbins + k] == 0) continue;
		last = k;
		if (c + hs > target) { sel = k; break; }
		c += hs;
	}
	if (sel < 0)
	{
		// numerical corner case (rounding): take the largest non-empty bin
		sel = (last < 0) ? 0 : last;
		if (last >= 0) c -= hsum[(size_t)b*nbins + last];
	}
	prefix[b] |= ((unsigned int)sel) << shift;
	below[b] = c;
}

// Count-based selection for maximum_significants: find v such that the number of elements >= v is
// >= maxsig, scanning descending.  Uses the same histograms (counts).
__global__ void threshold_select_count(
		const unsigned int * __restrict__ hcnt,
		int nbins, int shift, int B,
		unsigned int * __restrict__ prefix,
		unsigned int * __restrict__ above,   // [b] count strictly above current prefix range
		int maxsig)
{
	int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= B) return;
	unsigned int c = above[b];
	int sel = 0;
	for (int k = nbins-1; k >= 0; k--)
	{
		unsigned int hc = hcnt[(size_t)b*nbins + k];
		if (hc == 0) continue;
		if (c + hc >= (unsigned int)maxsig) { sel = k; break; }
		c += hc;
		sel = k;
	}
	prefix[b] |= ((unsigned int)sel) << shift;
	above[b] = c;
}

// --------------------------------------------------------------------------------------------
// Significance mask in RELION's hidden-variable layout + count
// --------------------------------------------------------------------------------------------
__global__ void significance_mask(
		const float * __restrict__ D, int ldo,
		const int * __restrict__ ihid_orient,
		int no, int nt,
		const unsigned int * __restrict__ thrbits,  // [b] float bits of v*
		size_t hidden_size,
		unsigned char * __restrict__ mask,          // [b*hidden_size + ihidden]
		unsigned int * __restrict__ count)          // [b]
{
	int b = blockIdx.y;
	float v = __uint_as_float(thrbits[b]);
	size_t n = (size_t)no * nt;
	unsigned int mycnt = 0;
	for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
	{
		int t = i / no;
		int o = i - (size_t)t * no;
		float w = D[((size_t)b*nt + t) * ldo + o];
		if (w > 0.f && w >= v)
		{
			mask[(size_t)b*hidden_size + (size_t)ihid_orient[o]*nt + t] = 1;
			mycnt++;
		}
	}
	__shared__ unsigned int s[FAST_BLOCK];
	s[threadIdx.x] = mycnt;
	__syncthreads();
	for (int j = blockDim.x/2; j > 0; j >>= 1)
	{
		if (threadIdx.x < j) s[threadIdx.x] += s[threadIdx.x + j];
		__syncthreads();
	}
	if (threadIdx.x == 0) atomicAdd(&count[b], s[0]);
}


// ============================================================================================
//                         Dense fine pass (broad posteriors)
// Fine orientation o = oc*nor + ior, fine translation t = tc*ntr + itr.
// ============================================================================================

// Y (scoring, masked image) and Z (backprojection, unmasked image) columns for (b,t)
__global__ void build_YZ_fine(
		const float * __restrict__ X,    // per particle [re(npix), im(npix)] masked image
		const float * __restrict__ Xn,   // per particle [re(npix), im(npix)] unmasked image
		const float * __restrict__ Fs,   // per particle [npix] scoring factor M s C
		const float * __restrict__ Fz,   // per particle [npix] store factor C' Mst
		const int * __restrict__ px, const int * __restrict__ py,       // projection-mapping coords
		const int * __restrict__ pxb, const int * __restrict__ pyb,     // backprojection-mapping coords
		const float * __restrict__ tx, const float * __restrict__ ty,   // [t]
		int npix, int nt, int ldk,
		float * __restrict__ Y, float * __restrict__ Z)
{
	int b = blockIdx.z;
	int t = blockIdx.y;
	int p = blockIdx.x * blockDim.x + threadIdx.x;
	size_t col = ((size_t)b*nt + t) * ldk;
	if (p < npix)
	{
		const float *Xb = X + (size_t)b * 2 * npix;
		const float *Xnb = Xn + (size_t)b * 2 * npix;
		float s, c;
		sincosf(px[p] * tx[t] + py[p] * ty[t], &s, &c);
		float xr = Xb[p], xi = Xb[npix + p], f = Fs[(size_t)b*npix + p];
		Y[col + p]        = f * (c * xr - s * xi);
		Y[col + npix + p] = f * (c * xi + s * xr);
		if (pxb[p] != px[p] || pyb[p] != py[p])
			sincosf(pxb[p] * tx[t] + pyb[p] * ty[t], &s, &c);
		xr = Xnb[p]; xi = Xnb[npix + p]; f = Fz[(size_t)b*npix + p];
		Z[col + p]        = f * (c * xr - s * xi);
		Z[col + npix + p] = f * (c * xi + s * xr);
	}
	if (p < ldk - 2*npix)
	{
		Y[col + 2*npix + p] = 0.f;
		Z[col + 2*npix + p] = 0.f;
	}
}

// diff2 for fine samples whose coarse parent is significant; others -> +inf. Per particle min.
__global__ void fine_diff2_and_min(
		float * __restrict__ D, int ldo,
		const float * __restrict__ Amat, const float * __restrict__ Bc,
		int no, int nt, int nor, int ntr, int ntc,
		const int * __restrict__ ihid_c,                // [oc] -> iorientclass
		const unsigned char * __restrict__ cmask,       // coarse significance, RELION layout
		const int * __restrict__ slot, size_t hidden_size,
		unsigned int * __restrict__ minOrd)
{
	int b = blockIdx.y;
	const unsigned char *mk = cmask + (size_t)slot[b] * hidden_size;
	size_t n = (size_t)no * nt;
	float mymin = FLT_MAX;
	for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
	{
		int t = i / no;
		int o = i - (size_t)t * no;
		size_t idx = ((size_t)b*nt + t) * ldo + o;
		int oc = o / nor, tc = t / ntr;
		if (mk[(size_t)ihid_c[oc] * ntc + tc])
		{
			float d = Amat[(size_t)b*ldo + o] + Bc[b] - D[idx];
			D[idx] = d;
			mymin = fminf(mymin, d);
		}
		else
			D[idx] = INFINITY;
	}
	__shared__ float s[FAST_BLOCK];
	s[threadIdx.x] = mymin;
	__syncthreads();
	for (int j = blockDim.x/2; j > 0; j >>= 1)
	{
		if (threadIdx.x < j) s[threadIdx.x] = fminf(s[threadIdx.x], s[threadIdx.x + j]);
		__syncthreads();
	}
	if (threadIdx.x == 0) atomicMin(&minOrd[b], floatToOrdered(s[0]));
}

__global__ void fine_logweights_and_max(
		float * __restrict__ D, int ldo,
		const float * __restrict__ logpdf_c, const unsigned char * __restrict__ pdfzero_c,
		const float * __restrict__ pdfoff_c, const unsigned char * __restrict__ offzero_c, // [b*ntc + tc]
		const unsigned int * __restrict__ minOrd,
		int no, int nt, int nor, int ntr, int ntc,
		unsigned int * __restrict__ maxOrd)
{
	int b = blockIdx.y;
	size_t n = (size_t)no * nt;
	float mn = orderedToFloat(minOrd[b]);
	float mymax = -FLT_MAX;
	for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
	{
		int t = i / no;
		int o = i - (size_t)t * no;
		size_t idx = ((size_t)b*nt + t) * ldo + o;
		int oc = o / nor, tc = t / ntr;
		float d = D[idx];
		float lw;
		if (!(d < INFINITY) || d < mn || pdfzero_c[oc] || offzero_c[b*ntc + tc])
			lw = -INFINITY;
		else
		{
			lw = logpdf_c[oc] + pdfoff_c[b*ntc + tc] + mn - d;
			mymax = fmaxf(mymax, lw);
		}
		D[idx] = lw;
	}
	__shared__ float s[FAST_BLOCK];
	s[threadIdx.x] = mymax;
	__syncthreads();
	for (int j = blockDim.x/2; j > 0; j >>= 1)
	{
		if (threadIdx.x < j) s[threadIdx.x] = fmaxf(s[threadIdx.x], s[threadIdx.x + j]);
		__syncthreads();
	}
	if (threadIdx.x == 0) atomicMax(&maxOrd[b], floatToOrdered(s[0]));
}

// exp + sum + argmax with RELION fine hidden index ((ihidden*nor + ior)*ntr + itr), ihidden = iorientclass*ntc + tc
__global__ void fine_exp_sum_argmax(
		float * __restrict__ D, int ldo,
		const unsigned int * __restrict__ maxOrd,
		const int * __restrict__ ihid_c,
		int no, int nt, int nor, int ntr, int ntc,
		double * __restrict__ sumw, unsigned long long * __restrict__ argmax)
{
	int b = blockIdx.y;
	size_t n = (size_t)no * nt;
	float add = 50.f - orderedToFloat(maxOrd[b]);
	double mysum = 0.;
	unsigned long long myarg = 0ull;
	for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
	{
		int t = i / no;
		int o = i - (size_t)t * no;
		size_t idx = ((size_t)b*nt + t) * ldo + o;
		float a = D[idx] + add;
		float w = (a < -88.f) ? 0.f : expf(a);
		D[idx] = w;
		mysum += w;
		if (w > 0.f)
		{
			int oc = o / nor, tc = t / ntr;
			unsigned long long ih = (((unsigned long long)ihid_c[oc] * ntc + tc) * nor + (o - oc*nor)) * ntr + (t - tc*ntr);
			// fine hidden indices can exceed 32 bits only for huge samplings; keep 32 low bits ordering
			unsigned long long key = ((unsigned long long)__float_as_uint(w) << 32) | (unsigned long long)(0xffffffffu - (unsigned int)ih);
			if (key > myarg) myarg = key;
		}
	}
	__shared__ double s[FAST_BLOCK];
	__shared__ unsigned long long sa[FAST_BLOCK];
	s[threadIdx.x] = mysum;
	sa[threadIdx.x] = myarg;
	__syncthreads();
	for (int j = blockDim.x/2; j > 0; j >>= 1)
	{
		if (threadIdx.x < j)
		{
			s[threadIdx.x] += s[threadIdx.x + j];
			if (sa[threadIdx.x + j] > sa[threadIdx.x]) sa[threadIdx.x] = sa[threadIdx.x + j];
		}
		__syncthreads();
	}
	if (threadIdx.x == 0)
	{
		atomicAdd(&sumw[b], s[0]);
		atomicMax(&argmax[b], sa[0]);
	}
}

// W = (w >= thr) ? w / sum : 0, in place
__global__ void normalise_threshold(
		float * __restrict__ D, int ldo, int no, int nt,
		const unsigned int * __restrict__ thrbits, const double * __restrict__ sumw)
{
	int b = blockIdx.y;
	float v = __uint_as_float(thrbits[b]);
	float inv = (float)(1. / sumw[b]);
	size_t n = (size_t)no * nt;
	for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
	{
		int t = i / no;
		int o = i - (size_t)t * no;
		size_t idx = ((size_t)b*nt + t) * ldo + o;
		float w = D[idx];
		D[idx] = (w > 0.f && w >= v) ? w * inv : 0.f;
	}
}

// Wsum[o, b] = sum_t W[o,(b,t)]  (ld = ldo); also accumulates per-orientation totals owt[o]
__global__ void weight_sums_over_t(
		const float * __restrict__ W, int ldo, int no, int nt, int nb,
		float * __restrict__ Wsum, float * __restrict__ owt)
{
	int o = blockIdx.x * blockDim.x + threadIdx.x;
	if (o >= no) return;
	float tot = 0.f;
	for (int b = 0; b < nb; b++)
	{
		float sacc = 0.f;
		for (int t = 0; t < nt; t++)
			sacc += W[((size_t)b*nt + t) * ldo + o];
		Wsum[(size_t)b*ldo + o] = sacc;
		tot += sacc;
	}
	owt[o] += tot;
}

// Tsum[b*nt + t] = sum_o W[o,(b,t)]  (one block per column)
__global__ void weight_sums_over_o(
		const float * __restrict__ W, int ldo, int no,
		float * __restrict__ Tsum)
{
	size_t col = blockIdx.x;
	float sacc = 0.f;
	for (int o = threadIdx.x; o < no; o += blockDim.x)
		sacc += W[col * ldo + o];
	__shared__ float s[FAST_BLOCK];
	s[threadIdx.x] = sacc;
	__syncthreads();
	for (int j = blockDim.x/2; j > 0; j >>= 1)
	{
		if (threadIdx.x < j) s[threadIdx.x] += s[threadIdx.x + j];
		__syncthreads();
	}
	if (threadIdx.x == 0) Tsum[col] = s[0];
}

// Accumulate orientation weights per (class, direction): one atomic per orientation
__global__ void accumulate_direction_weights(
		const float * __restrict__ Wsum, int ldo, int no, int nb, int nor,
		const int * __restrict__ ihid_c, int nr_psi, int nr_dir,
		double * __restrict__ dirw)    // [iclass*nr_dir + idir]
{
	int o = blockIdx.x * blockDim.x + threadIdx.x;
	if (o >= no) return;
	double sacc = 0.;
	for (int b = 0; b < nb; b++)
		sacc += Wsum[(size_t)b*ldo + o];
	if (sacc != 0.)
	{
		int ioc = ihid_c[o / nor];               // iclass*nr_dir*nr_psi + idir*nr_psi + ipsi
		int iclass = ioc / (nr_dir * nr_psi);
		int idir = (ioc - iclass * nr_dir * nr_psi) / nr_psi;
		atomicAdd(&dirw[(size_t)iclass * nr_dir + idir], sacc);
	}
}

// Per particle, per compact pixel: XA = Cw Re sum_t conj(T X) V(t); AA = Cw^2 AAraw; S2 = AA - 2XA + |X|^2 Wtot
__global__ void pixel_stats(
		const float * __restrict__ X,     // per particle [re, im] (npix each), masked image
		const float * __restrict__ Cw,    // per particle [npix] wavg CTF factor
		const float * __restrict__ V,     // (b*nt + t)*ldk + p
		const float * __restrict__ AAraw, // b*ldp2 + p
		const float * __restrict__ Wtot,  // [b]
		const int * __restrict__ px, const int * __restrict__ py,
		const float * __restrict__ tx, const float * __restrict__ ty,
		int npix, int nt, int ldk, int ldp2,
		float * __restrict__ S2, float * __restrict__ AA, float * __restrict__ XA)   // b*npix + p
{
	int b = blockIdx.y;
	int p = blockIdx.x * blockDim.x + threadIdx.x;
	if (p >= npix) return;
	const float *Xb = X + (size_t)b * 2 * npix;
	float xr = Xb[p], xi = Xb[npix + p];
	float acc = 0.f;
	for (int t = 0; t < nt; t++)
	{
		float s, c;
		sincosf(px[p] * tx[t] + py[p] * ty[t], &s, &c);
		float tr = c * xr - s * xi, ti = c * xi + s * xr;
		size_t col = ((size_t)b*nt + t) * ldk;
		acc += tr * V[col + p] + ti * V[col + npix + p];
	}
	float cw = Cw[(size_t)b*npix + p];
	float xa = cw * acc;
	float aa = cw * cw * AAraw[(size_t)b*ldp2 + p];
	XA[(size_t)b*npix + p] = xa;
	AA[(size_t)b*npix + p] = aa;
	S2[(size_t)b*npix + p] = aa - 2.f * xa + (xr*xr + xi*xi) * Wtot[b];
}

// Same quantities as pixel_stats, for one class of many: S2 is accumulated over classes, and the scale-correction
// sums are reduced on the fly into per-particle scalars (only pixels with vmask != 0 count, as in storeWeightedSums).
__global__ void pixel_stats_acc(
		const float * __restrict__ X, const float * __restrict__ Cw, const float * __restrict__ V,
		const float * __restrict__ AAraw, const float * __restrict__ Wtot,
		const int * __restrict__ px, const int * __restrict__ py,
		const float * __restrict__ tx, const float * __restrict__ ty,
		int npix, int nt, int ldk, int ldp2,
		float * __restrict__ S2, const unsigned char * __restrict__ vmask, double * __restrict__ AAsum, double * __restrict__ XAsum)
{
	int b = blockIdx.y;
	int p = blockIdx.x * blockDim.x + threadIdx.x;
	double aa_d = 0., xa_d = 0.;
	if (p < npix)
	{
		const float *Xb = X + (size_t)b * 2 * npix;
		float xr = Xb[p], xi = Xb[npix + p];
		float acc = 0.f;
		for (int t = 0; t < nt; t++)
		{
			float s, c;
			sincosf(px[p] * tx[t] + py[p] * ty[t], &s, &c);
			float tr = c * xr - s * xi, ti = c * xi + s * xr;
			size_t col = ((size_t)b*nt + t) * ldk;
			acc += tr * V[col + p] + ti * V[col + npix + p];
		}
		float cw = Cw[(size_t)b*npix + p];
		float xa = cw * acc;
		float aa = cw * cw * AAraw[(size_t)b*ldp2 + p];
		S2[(size_t)b*npix + p] += aa - 2.f * xa + (xr*xr + xi*xi) * Wtot[b];
		if (vmask != NULL && vmask[p]) { aa_d = aa; xa_d = xa; }
	}
	if (vmask == NULL) return;
	__shared__ double sa[128], sx[128];
	sa[threadIdx.x] = aa_d; sx[threadIdx.x] = xa_d;
	__syncthreads();
	for (int j = blockDim.x / 2; j > 0; j >>= 1)
	{
		if (threadIdx.x < j) { sa[threadIdx.x] += sa[threadIdx.x + j]; sx[threadIdx.x] += sx[threadIdx.x + j]; }
		__syncthreads();
	}
	if (threadIdx.x == 0) { atomicAdd(&AAsum[b], sa[0]); atomicAdd(&XAsum[b], sx[0]); }
}

// ---- multi-class dense pass helpers (whole-bank GEMMs instead of per-class loops)
// U(b,t) = Cw(b) * shift_t(X_b)   (same layout as Y in build_YZ_fine; padding zeroed)
__global__ void build_U(const float * __restrict__ X, const float * __restrict__ Cw,
		const int * __restrict__ px, const int * __restrict__ py, const float * __restrict__ tx, const float * __restrict__ ty,
		int npix, int nt, int ldk, float * __restrict__ U)
{
	int b = blockIdx.z, t = blockIdx.y;
	int p = blockIdx.x * blockDim.x + threadIdx.x;
	size_t col = ((size_t)b*nt + t) * ldk;
	if (p < npix)
	{
		const float *Xb = X + (size_t)b * 2 * npix;
		float s, c;
		sincosf(px[p] * tx[t] + py[p] * ty[t], &s, &c);
		float xr = Xb[p], xi = Xb[npix + p], f = Cw[(size_t)b*npix + p];
		U[col + p]        = f * (c * xr - s * xi);
		U[col + npix + p] = f * (c * xi + s * xr);
	}
	if (p < ldk - 2*npix)
		U[col + 2*npix + p] = 0.f;
}
// Cw2(b) = Cw(b)^2, padded to ldp2
__global__ void build_Cw2(const float * __restrict__ Cw, int npix, int ldp2, int nb, float * __restrict__ Cw2)
{
	int b = blockIdx.y;
	int p = blockIdx.x * blockDim.x + threadIdx.x;
	if (p >= ldp2) return;
	float c = (p < npix) ? Cw[(size_t)b*npix + p] : 0.f;
	Cw2[(size_t)b*ldp2 + p] = c * c;
}
// masked copies of the projection banks: pixels where the orientation's class has data_vs_prior <= 3 are zeroed
__global__ void mask_banks(const float * __restrict__ C, const float * __restrict__ A, const int * __restrict__ oclass,
		const unsigned char * __restrict__ vmask, int npix, int ldk, int ldp2, long nof, float * __restrict__ Cm, float * __restrict__ Am)
{
	// orientations on the x axis of the grid: more than 65535 (the y-axis limit) with several classes
	long o = blockIdx.x;
	int p = blockIdx.y * blockDim.x + threadIdx.x;
	if (o >= nof || p >= ldk) return;
	int q = (p < npix) ? p : ((p < 2*npix) ? p - npix : -1);
	bool m = (q >= 0) && vmask[(size_t)oclass[o] * npix + q];
	Cm[(size_t)o*ldk + p] = m ? C[(size_t)o*ldk + p] : 0.f;
	if (p < ldp2)
	{
		bool ma = (p < npix) && vmask[(size_t)oclass[o] * npix + p];
		Am[(size_t)o*ldp2 + p] = ma ? A[(size_t)o*ldp2 + p] : 0.f;
	}
}
// out[b] = sum_{j < ncol} sum_{o < nof} W[(b*ncol + j)*ldw + o] * G[(b*ncol + j)*ldg + o]
__global__ void dot_reduce(const float * __restrict__ W, int ldw, const float * __restrict__ G, int ldg, long nof, int ncol, double * __restrict__ out)
{
	int b = blockIdx.x;
	double acc = 0.;
	for (int j = 0; j < ncol; j++)
	{
		const float *w = W + ((size_t)b*ncol + j) * ldw, *g = G + ((size_t)b*ncol + j) * ldg;
		for (long o = threadIdx.x; o < nof; o += blockDim.x)
			acc += (double)w[o] * (double)g[o];
	}
	__shared__ double sh[256];
	sh[threadIdx.x] = acc;
	__syncthreads();
	for (int s = blockDim.x/2; s > 0; s >>= 1) { if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s]; __syncthreads(); }
	if (threadIdx.x == 0) out[b] = sh[0];
}

// Backproject the slice bank (one orientation per blockIdx.y)
__global__ void backproject_slice_bank(
		const float * __restrict__ SD, int ldk,   // [o*ldk + p] re, [o*ldk + npix + p] im
		const float * __restrict__ SW, int ldp2,  // [o*ldp2 + p]
		const float * __restrict__ owt,           // [o] total weight, skip if 0
		const XFLOAT * __restrict__ eulers,       // 9 per orientation
		const int * __restrict__ pxb, const int * __restrict__ pyb,
		int npix,
		XFLOAT *g_model_real, XFLOAT *g_model_imag, XFLOAT *g_model_weight,
		int max_r2, XFLOAT padding_factor,
		unsigned mdl_x, unsigned mdl_y, int mdl_inity, int mdl_initz, long n_orient, int pchunk, int mdl_z,
		FastProj pj, int sgd)   // sgd: backproject residuals SD - SW*P (VDAM / --grad), P = reference projection
{
	// blockIdx.y selects a chunk of pixels: blocks in flight then cover a smaller part of the volume (L2 locality)
	const int pbeg = blockIdx.y * pchunk;
	const int pend = min(npix, pbeg + pchunk);
	for (long o = blockIdx.x; o < n_orient; o += gridDim.x)
	{
	if (owt[o] == 0.f) continue;
	for (int p = pbeg + threadIdx.x; p < pend; p += blockDim.x)
	{
	XFLOAT Fweight = SW[(size_t)o*ldp2 + p];
	if (!(Fweight > (XFLOAT)0.0)) continue;
	XFLOAT real = SD[(size_t)o*ldk + p];
	XFLOAT imag = SD[(size_t)o*ldk + npix + p];
	const XFLOAT *e = eulers + (size_t)o*9;
	int x = pxb[p], y = pyb[p];
	if (sgd)
	{
		XFLOAT pr, pim;
		fastProject(pj, x, y, e, pr, pim);
		real -= Fweight * pr;
		imag -= Fweight * pim;
	}
	XFLOAT xp = (e[0] * x + e[1] * y ) * padding_factor;
	XFLOAT yp = (e[3] * x + e[4] * y ) * padding_factor;
	XFLOAT zp = (e[6] * x + e[7] * y ) * padding_factor;
	int max_r2_vol = max_r2 * padding_factor * padding_factor;
	if ( ( xp * xp + yp * yp  + zp * zp ) > max_r2_vol)
		continue;
	if (xp < (XFLOAT) 0.0)
	{
		xp = -xp; yp = -yp; zp = -zp; imag = -imag;
	}
	int x0 = floorf(xp);
	XFLOAT fx = xp - x0;
	int x1 = x0 + 1;
	int y0 = floorf(yp);
	XFLOAT fy = yp - y0;
	y0 -= mdl_inity;
	int y1 = y0 + 1;
	int z0 = floorf(zp);
	XFLOAT fz = zp - z0;
	z0 -= mdl_initz;
	int z1 = z0 + 1;
	XFLOAT mfx = (XFLOAT)1.0 - fx;
	XFLOAT mfy = (XFLOAT)1.0 - fy;
	XFLOAT mfz = (XFLOAT)1.0 - fz;
	size_t xy = (size_t)mdl_x * mdl_y;
	#define FAST_BP_ADD(zz, yy, xx, dd) { size_t ii = (size_t)(zz) * xy + (size_t)(yy) * mdl_x + (xx); \
		atomicAdd(&g_model_real[ii], (dd) * real); atomicAdd(&g_model_imag[ii], (dd) * imag); atomicAdd(&g_model_weight[ii], (dd) * Fweight); }
	FAST_BP_ADD(z0, y0, x0, mfz * mfy * mfx);
	FAST_BP_ADD(z0, y0, x1, mfz * mfy *  fx);
	FAST_BP_ADD(z0, y1, x0, mfz *  fy * mfx);
	FAST_BP_ADD(z0, y1, x1, mfz *  fy *  fx);
	if (mdl_z > 1) {   // 2D models (2D classification) have a single z plane
	FAST_BP_ADD(z1, y0, x0,  fz * mfy * mfx);
	FAST_BP_ADD(z1, y0, x1,  fz * mfy *  fx);
	FAST_BP_ADD(z1, y1, x0,  fz *  fy * mfx);
	FAST_BP_ADD(z1, y1, x1,  fz *  fy *  fx);
	}
	}
	}
	#undef FAST_BP_ADD
}


// ============================================================================================
//               Subset ("sparse") route: per-particle lists of fine orientations
// Entry e = (particle b, coarse orientation oc, oversampled rotation ior); fine orientation o = oc*nor+ior.
// Per particle the scores are stored contiguously: D_b[e_local + t*n_e_b], t = tc*ntr + itr.
// ============================================================================================

// Count, per particle, coarse orientations with at least one significant coarse translation
__global__ void subset_count(
		const unsigned char * __restrict__ cmask, size_t hidden_size,
		const int * __restrict__ slot, const int * __restrict__ ihid_c, int no, int ntc,
		int * __restrict__ count)
{
	int b = blockIdx.x;
	const unsigned char *mk = cmask + (size_t)slot[b] * hidden_size;
	int c = 0;
	for (int oc = threadIdx.x; oc < no; oc += blockDim.x)
	{
		const unsigned char *m = mk + (size_t)ihid_c[oc] * ntc;
		for (int t = 0; t < ntc; t++) if (m[t]) { c++; break; }
	}
	__shared__ int s[FAST_BLOCK];
	s[threadIdx.x] = c;
	__syncthreads();
	for (int j = blockDim.x/2; j > 0; j >>= 1)
	{
		if (threadIdx.x < j) s[threadIdx.x] += s[threadIdx.x + j];
		__syncthreads();
	}
	if (threadIdx.x == 0) count[b] = s[0];
}

// Fill the per-particle list of significant coarse orientations (ascending oc) and translation bitmasks
__global__ void subset_fill(
		const unsigned char * __restrict__ cmask, size_t hidden_size,
		const int * __restrict__ slot, const int * __restrict__ ihid_c, int no, int ntc, int nw,
		const int * __restrict__ ocoff,             // [b] offset into oc list
		int * __restrict__ oclist,                  // [ocoff[b] + i] = oc
		unsigned int * __restrict__ tcbits)         // [(ocoff[b] + i)*nw + w]
{
	int b = blockIdx.x;
	const unsigned char *mk = cmask + (size_t)slot[b] * hidden_size;
	__shared__ int s_base;
	__shared__ int s_scan[FAST_BLOCK];
	if (threadIdx.x == 0) s_base = 0;
	__syncthreads();
	for (int oc0 = 0; oc0 < no; oc0 += blockDim.x)
	{
		int oc = oc0 + threadIdx.x;
		int flag = 0;
		if (oc < no)
		{
			const unsigned char *m = mk + (size_t)ihid_c[oc] * ntc;
			for (int t = 0; t < ntc; t++) if (m[t]) { flag = 1; break; }
		}
		s_scan[threadIdx.x] = flag;
		__syncthreads();
		// inclusive Hillis-Steele scan
		for (int d = 1; d < blockDim.x; d <<= 1)
		{
			int v = (threadIdx.x >= d) ? s_scan[threadIdx.x - d] : 0;
			__syncthreads();
			s_scan[threadIdx.x] += v;
			__syncthreads();
		}
		if (flag)
		{
			int pos = ocoff[b] + s_base + s_scan[threadIdx.x] - 1;
			oclist[pos] = oc;
			const unsigned char *m = mk + (size_t)ihid_c[oc] * ntc;
			for (int w = 0; w < nw; w++)
			{
				unsigned int bits = 0;
				for (int k = 0; k < 32 && w*32 + k < ntc; k++)
					if (m[w*32 + k]) bits |= (1u << k);
				tcbits[(size_t)pos * nw + w] = bits;
			}
		}
		__syncthreads();
		if (threadIdx.x == blockDim.x - 1) s_base += s_scan[threadIdx.x];
		__syncthreads();
	}
}

// Projections for entries [e0, e0+n): P[e*ldk + p], and A[e] = sum_p a_b[p] |P_p|^2
template <bool TAB>
__global__ void subset_project_t(
		FastProj projector,
		const XFLOAT * __restrict__ eulers_f,      // fine orientations (global list)
		const int * __restrict__ e_part,           // [e] -> local particle index (into a)
		const int * __restrict__ e_orient,         // [e] -> fine orientation index o
		const int * __restrict__ px, const int * __restrict__ py,
		const float * __restrict__ a, int ldp2,    // [b*ldp2 + p]
		int npix, int ldk, long e0, long n,
		float * __restrict__ P, float * __restrict__ A,
		const int * __restrict__ e_class = NULL, int want_class = -1,   // several classes: only the entries of want_class,
		const FastProj * __restrict__ projs = NULL)                     // or (projs) each entry with its class's projector
{
	__shared__ XFLOAT eu[9];
	__shared__ float s[FAST_BLOCK];
	int pend = max(npix, ldk - 2*npix);
	for (long e = e0 + blockIdx.x; e < e0 + n; e += gridDim.x)
	{
		if (!TAB && e_class != NULL && e_class[e] != want_class) continue;   // uniform within the block
		const FastProj pj = TAB ? projs[e_class[e]] : projector;
		__syncthreads();
		if (threadIdx.x < 9) eu[threadIdx.x] = eulers_f[(size_t)e_orient[e] * 9 + threadIdx.x];
		__syncthreads();
		const float *ab = a + (size_t)e_part[e]*ldp2;
		float *Pe = P + (size_t)e*ldk;
		float acc = 0.f;
		for (int p = threadIdx.x; p < pend; p += blockDim.x)
		{
			if (p < npix)
			{
				XFLOAT re, im;
				fastProject(pj, px[p], py[p], eu, re, im);
				Pe[p] = re;
				Pe[npix + p] = im;
				acc += ab[p] * (re*re + im*im);
			}
			if (p < ldk - 2*npix)
				Pe[2*npix + p] = 0.f;
		}
		s[threadIdx.x] = acc;
		__syncthreads();
		for (int j = blockDim.x/2; j > 0; j >>= 1)
		{
			if (threadIdx.x < j) s[threadIdx.x] += s[threadIdx.x + j];
			__syncthreads();
		}
		if (threadIdx.x == 0) A[e] = s[0];
	}
}
#define subset_project subset_project_t<false>
#define subset_project_tab subset_project_t<true>

// Segmented helpers: particle b (blockIdx.y) owns D[seg[b] .. seg[b] + ne[b]*nt), element (el, t) at el + t*ne[b]
__global__ void subset_diff2_min(
		float * __restrict__ D, const long * __restrict__ seg, const int * __restrict__ ne, const long * __restrict__ ebase,
		const float * __restrict__ A, const float * __restrict__ Bc,
		const unsigned int * __restrict__ tcbits, const int * __restrict__ e_ocpos, int nw,
		int nt, int ntr,
		unsigned int * __restrict__ minOrd)
{
	int b = blockIdx.y;
	long n = (long)ne[b] * nt;
	float *Db = D + seg[b];
	float mymin = FLT_MAX;
	for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x)
	{
		int t = i / ne[b];
		int el = i - (long)t * ne[b];
		long e = ebase[b] + el;
		int tc = t / ntr;
		unsigned int bits = tcbits[(size_t)e_ocpos[e] * nw + (tc >> 5)];
		if ((bits >> (tc & 31)) & 1u)
		{
			float d = A[e] + Bc[b] - Db[i];
			Db[i] = d;
			mymin = fminf(mymin, d);
		}
		else
			Db[i] = INFINITY;
	}
	__shared__ float s[FAST_BLOCK];
	s[threadIdx.x] = mymin;
	__syncthreads();
	for (int j = blockDim.x/2; j > 0; j >>= 1)
	{
		if (threadIdx.x < j) s[threadIdx.x] = fminf(s[threadIdx.x], s[threadIdx.x + j]);
		__syncthreads();
	}
	if (threadIdx.x == 0) atomicMin(&minOrd[b], floatToOrdered(s[0]));
}

__global__ void subset_logw_max(
		float * __restrict__ D, const long * __restrict__ seg, const int * __restrict__ ne, const long * __restrict__ ebase,
		const float * __restrict__ e_logpdf, const unsigned char * __restrict__ e_pdfzero,
		const float * __restrict__ pdfoff, const unsigned char * __restrict__ offzero, int ntc,   // [b*ntc + tc]
		const unsigned int * __restrict__ minOrd, int nt, int ntr,
		unsigned int * __restrict__ maxOrd)
{
	int b = blockIdx.y;
	long n = (long)ne[b] * nt;
	float *Db = D + seg[b];
	float mn = orderedToFloat(minOrd[b]);
	float mymax = -FLT_MAX;
	for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x)
	{
		int t = i / ne[b];
		int el = i - (long)t * ne[b];
		long e = ebase[b] + el;
		int tc = t / ntr;
		float d = Db[i];
		float lw;
		if (!(d < INFINITY) || d < mn || e_pdfzero[e] || offzero[b*ntc + tc])
			lw = -INFINITY;
		else
		{
			lw = e_logpdf[e] + pdfoff[b*ntc + tc] + mn - d;
			mymax = fmaxf(mymax, lw);
		}
		Db[i] = lw;
	}
	__shared__ float s[FAST_BLOCK];
	s[threadIdx.x] = mymax;
	__syncthreads();
	for (int j = blockDim.x/2; j > 0; j >>= 1)
	{
		if (threadIdx.x < j) s[threadIdx.x] = fmaxf(s[threadIdx.x], s[threadIdx.x + j]);
		__syncthreads();
	}
	if (threadIdx.x == 0) atomicMax(&maxOrd[b], floatToOrdered(s[0]));
}

__global__ void subset_exp_sum_argmax(
		float * __restrict__ D, const long * __restrict__ seg, const int * __restrict__ ne, const long * __restrict__ ebase,
		const int * __restrict__ e_ihid, const int * __restrict__ e_ior,
		const unsigned int * __restrict__ maxOrd, int nt, int ntr, int ntc, int nor,
		double * __restrict__ sumw, unsigned long long * __restrict__ argmax)
{
	int b = blockIdx.y;
	long n = (long)ne[b] * nt;
	float *Db = D + seg[b];
	float add = 50.f - orderedToFloat(maxOrd[b]);
	double mysum = 0.;
	unsigned long long myarg = 0ull;
	for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x)
	{
		int t = i / ne[b];
		int el = i - (long)t * ne[b];
		float a = Db[i] + add;
		float w = (a < -88.f) ? 0.f : expf(a);
		Db[i] = w;
		mysum += w;
		if (w > 0.f)
		{
			long e = ebase[b] + el;
			int tc = t / ntr;
			unsigned long long ih = (((unsigned long long)e_ihid[e] * ntc + tc) * nor + e_ior[e]) * ntr + (t - tc*ntr);
			unsigned long long key = ((unsigned long long)__float_as_uint(w) << 32) | (unsigned long long)(0xffffffffu - (unsigned int)ih);
			if (key > myarg) myarg = key;
		}
	}
	__shared__ double s[FAST_BLOCK];
	__shared__ unsigned long long sa[FAST_BLOCK];
	s[threadIdx.x] = mysum;
	sa[threadIdx.x] = myarg;
	__syncthreads();
	for (int j = blockDim.x/2; j > 0; j >>= 1)
	{
		if (threadIdx.x < j)
		{
			s[threadIdx.x] += s[threadIdx.x + j];
			if (sa[threadIdx.x + j] > sa[threadIdx.x]) sa[threadIdx.x] = sa[threadIdx.x + j];
		}
		__syncthreads();
	}
	if (threadIdx.x == 0)
	{
		atomicAdd(&sumw[b], s[0]);
		atomicMax(&argmax[b], sa[0]);
	}
}

// Segmented radix-select histogram (same semantics as threshold_hist)
__global__ void subset_threshold_hist(
		const float * __restrict__ D, const long * __restrict__ seg, const int * __restrict__ ne, int nt,
		const unsigned int * __restrict__ prefix, const unsigned int prefix_mask, int shift, int nbins,
		double * __restrict__ hsum, unsigned int * __restrict__ hcnt)
{
	extern __shared__ unsigned char smem[];
	double *ss = (double*)smem;
	unsigned int *sc = (unsigned int*)(ss + nbins);
	int b = blockIdx.y;
	for (int k = threadIdx.x; k < nbins; k += blockDim.x) { ss[k] = 0.; sc[k] = 0u; }
	__syncthreads();
	unsigned int pf = prefix[b];
	long n = (long)ne[b] * nt;
	const float *Db = D + seg[b];
	for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x)
	{
		float w = Db[i];
		if (w > 0.f)
		{
			unsigned int u = __float_as_uint(w);
			if ((u & prefix_mask) == pf)
			{
				int k = (u >> shift) & (nbins - 1);
				atomicAdd(&ss[k], (double)w);
				atomicAdd(&sc[k], 1u);
			}
		}
	}
	__syncthreads();
	for (int k = threadIdx.x; k < nbins; k += blockDim.x)
		if (sc[k])
		{
			atomicAdd(&hsum[(size_t)b*nbins + k], ss[k]);
			atomicAdd(&hcnt[(size_t)b*nbins + k], sc[k]);
		}
}

// W = (w >= thr) ? w/sum : 0 ; Wsum[e] = sum_t W ; Tsum[b*nt + t] (atomic)
__global__ void subset_normalise(
		float * __restrict__ D, const long * __restrict__ seg, const int * __restrict__ ne, const long * __restrict__ ebase, int nt,
		const unsigned int * __restrict__ thrbits, const double * __restrict__ sumw,
		float * __restrict__ Wsum, float * __restrict__ Tsum, unsigned int * __restrict__ nsig)
{
	int b = blockIdx.y;
	float v = __uint_as_float(thrbits[b]);
	float inv = (float)(1. / sumw[b]);
	int n_e = ne[b];
	float *Db = D + seg[b];
	unsigned int cnt = 0;
	for (int el = blockIdx.x * blockDim.x + threadIdx.x; el < n_e; el += gridDim.x * blockDim.x)
	{
		float ws = 0.f;
		for (int t = 0; t < nt; t++)
		{
			float w = Db[el + (long)t * n_e];
			w = (w > 0.f && w >= v) ? w * inv : 0.f;
			Db[el + (long)t * n_e] = w;
			ws += w;
			if (w > 0.f) cnt++;
		}
		Wsum[ebase[b] + el] = ws;
	}
	if (cnt) atomicAdd(&nsig[b], cnt);
}

__global__ void subset_tsum(
		const float * __restrict__ D, const long * __restrict__ seg, const int * __restrict__ ne, int nt,
		float * __restrict__ Tsum)   // [b*nt + t]
{
	int b = blockIdx.y;
	int t = blockIdx.x;
	int n_e = ne[b];
	const float *col = D + seg[b] + (long)t * n_e;
	float acc = 0.f;
	for (int el = threadIdx.x; el < n_e; el += blockDim.x) acc += col[el];
	__shared__ float s[FAST_BLOCK];
	s[threadIdx.x] = acc;
	__syncthreads();
	for (int j = blockDim.x/2; j > 0; j >>= 1)
	{
		if (threadIdx.x < j) s[threadIdx.x] += s[threadIdx.x + j];
		__syncthreads();
	}
	if (threadIdx.x == 0) Tsum[(size_t)b*nt + t] = s[0];
}

// AAraw[b*ldp2 + p] = sum_e Wsum[e] |P_e,p|^2 ; Wtot[b] = sum_e Wsum[e] (thread p==0)
// Several classes: scale-correction sums of particle b over the pixels where its entry's class has data_vs_prior > 3
// (vmask[class][p]), as in storeWeightedSums:
//   AA(b) = sum_e Wsum[e] sum_p m Cw[b][p]^2 |P_e[p]|^2 ;  XA(b) = sum_e sum_p m Re(P_e[p] conj Yp_e[p])
// with Yp_e = sum_t W[e][t] U_t (U: shifted image times Cw, build_U), i.e. the same sums as pixel_stats per class.
__global__ void subset_masked_sums(
		const float * __restrict__ P, const float * __restrict__ Yp, int ldk, const float * __restrict__ Wsum,
		const int * __restrict__ e_class, const unsigned char * __restrict__ vmask, const float * __restrict__ Cw,
		const int * __restrict__ ne, const long * __restrict__ ebase, long e0, int npix,
		double * __restrict__ AA, double * __restrict__ XA)
{
	const int b = blockIdx.x;
	const float *cw = Cw + (size_t)b * npix;
	double aa = 0., xa = 0.;
	for (int el = 0; el < ne[b]; el++)
	{
		const long e = ebase[b] + el;
		const float w = Wsum[e];
		if (w == 0.f) continue;
		const unsigned char *m = vmask + (size_t)e_class[e] * npix;
		const float *Pe = P + (size_t)e * ldk, *Ye = Yp + (size_t)(e - e0) * ldk;
		float a = 0.f, x = 0.f;
		for (int p = threadIdx.x; p < npix; p += blockDim.x)
			if (m[p])
			{
				const float pr = Pe[p], pi = Pe[npix + p], c = cw[p];
				a += c * c * (pr * pr + pi * pi);
				x += pr * Ye[p] + pi * Ye[npix + p];
			}
		aa += (double)w * a;
		xa += x;
	}
	__shared__ double sa[FAST_BLOCK], sx[FAST_BLOCK];
	sa[threadIdx.x] = aa; sx[threadIdx.x] = xa;
	__syncthreads();
	for (int j = blockDim.x / 2; j > 0; j >>= 1)
	{
		if (threadIdx.x < j) { sa[threadIdx.x] += sa[threadIdx.x + j]; sx[threadIdx.x] += sx[threadIdx.x + j]; }
		__syncthreads();
	}
	if (threadIdx.x == 0) { AA[b] = sa[0]; XA[b] = sx[0]; }
}

__global__ void subset_aaraw(
		const float * __restrict__ P, int ldk, const float * __restrict__ Wsum,
		const int * __restrict__ ne, const long * __restrict__ ebase, int npix, int ldp2,
		float * __restrict__ AAraw, float * __restrict__ Wtot)
{
	int b = blockIdx.y;
	int p = blockIdx.x * blockDim.x + threadIdx.x;
	if (p >= npix) return;
	float acc = 0.f, wt = 0.f;
	for (int el = 0; el < ne[b]; el++)
	{
		long e = ebase[b] + el;
		float w = Wsum[e];
		if (w != 0.f)
		{
			float re = P[(size_t)e*ldk + p], im = P[(size_t)e*ldk + npix + p];
			acc += w * (re*re + im*im);
			wt += w;
		}
	}
	AAraw[(size_t)b*ldp2 + p] = acc;
	if (p == 0) Wtot[b] = wt;
}

// Direction weights (dirw[iclass*nr_dir + idir] += Wsum[e])
__global__ void subset_direction_weights(
		const float * __restrict__ Wsum, const int * __restrict__ e_dirid,
		long ne_total, double * __restrict__ dirw)
{
	long e = blockIdx.x * (long)blockDim.x + threadIdx.x;
	if (e >= ne_total) return;
	float w = Wsum[e];
	if (w != 0.f)
		atomicAdd(&dirw[(size_t)e_dirid[e]], (double)w);
}

// Euler matrices exactly as cuda_kernel_make_eulers_3D<invert=true, doL=false, doR>: B = A(rot,tilt,psi) * R, stored transposed
__global__ void make_eulers_perturbed(
		const XFLOAT * __restrict__ rot, const XFLOAT * __restrict__ tilt, const XFLOAT * __restrict__ psi,
		const XFLOAT * __restrict__ R, int doR, long n, XFLOAT * __restrict__ eulers)
{
	long oid = blockIdx.x * (long)blockDim.x + threadIdx.x;
	if (oid >= n) return;
	XFLOAT A[9], B[9];
	XFLOAT ca, sa, cb, sb, cg, sg, cc, cs, sc, ss;
	XFLOAT a = rot[oid] * (XFLOAT)PI / (XFLOAT)180.0;
	XFLOAT bb = tilt[oid] * (XFLOAT)PI / (XFLOAT)180.0;
	XFLOAT g = psi[oid] * (XFLOAT)PI / (XFLOAT)180.0;
	sincosf(a, &sa, &ca);
	sincosf(bb, &sb, &cb);
	sincosf(g, &sg, &cg);
	cc = cb * ca; cs = cb * sa; sc = sb * ca; ss = sb * sa;
	A[0] = ( cg * cc - sg * sa); A[1] = ( cg * cs + sg * ca); A[2] = (-cg * sb );
	A[3] = (-sg * cc - cg * sa); A[4] = (-sg * cs + cg * ca); A[5] = ( sg * sb );
	A[6] = ( sc ); A[7] = ( ss ); A[8] = ( cb );
	if (doR)
	{
		for (int i = 0; i < 9; i++) B[i] = 0.f;
		for (int i = 0; i < 3; i++)
			for (int j = 0; j < 3; j++)
				for (int k = 0; k < 3; k++)
					B[i * 3 + j] += A[i * 3 + k] * R[k * 3 + j];
	}
	else
		for (int i = 0; i < 9; i++) B[i] = A[i];
	XFLOAT *eu = eulers + 9 * oid;
	eu[0] = B[0]; eu[1] = B[3]; eu[2] = B[6];
	eu[3] = B[1]; eu[4] = B[4]; eu[5] = B[7];
	eu[6] = B[2]; eu[7] = B[5]; eu[8] = B[8];
}

// Coarse local pass: per entry bitmask of significant coarse translations (w >= thr), per particle count
__global__ void subset_sigbits(
		const float * __restrict__ D, const long * __restrict__ seg, const int * __restrict__ ne, const long * __restrict__ ebase,
		int nt, int nw, const unsigned int * __restrict__ thrbits,
		unsigned int * __restrict__ sigbits, unsigned int * __restrict__ count)
{
	int b = blockIdx.y;
	float v = __uint_as_float(thrbits[b]);
	int n_e = ne[b];
	const float *Db = D + seg[b];
	unsigned int cnt = 0;
	for (int el = blockIdx.x * blockDim.x + threadIdx.x; el < n_e; el += gridDim.x * blockDim.x)
	{
		long e = ebase[b] + el;
		for (int w = 0; w < nw; w++)
		{
			unsigned int bits = 0;
			for (int k = 0; k < 32 && w*32 + k < nt; k++)
			{
				float x = Db[el + (long)(w*32 + k) * n_e];
				if (x > 0.f && x >= v) { bits |= (1u << k); cnt++; }
			}
			sigbits[(size_t)e * nw + w] = bits;
		}
	}
	if (cnt) atomicAdd(&count[b], cnt);
}

// Backprojection of per-entry slices: data = Un[e*ldk + p] (re), [.. + npix + p] (im) (already includes C' Mst),
// weight = Q_b[p] * Wsum[e]
__global__ void subset_backproject(
		const float * __restrict__ Un, int ldk, const float * __restrict__ Wsum,
		const float * __restrict__ Q, int ldp2, const int * __restrict__ e_part, const int * __restrict__ e_orient,
		const XFLOAT * __restrict__ eulers_f, const int * __restrict__ pxb, const int * __restrict__ pyb, int npix,
		long e0, long n,
		XFLOAT *g_model_real, XFLOAT *g_model_imag, XFLOAT *g_model_weight,
		int max_r2, XFLOAT padding_factor, unsigned mdl_x, unsigned mdl_y, int mdl_inity, int mdl_initz, int pchunk, int mdl_z,
		const int * __restrict__ e_class = NULL, int want_class = -1)   // several classes: only the entries of want_class
{
	// blockIdx.y selects a chunk of pixels: blocks in flight then cover a smaller part of the volume (L2 locality)
	const int pbeg = blockIdx.y * pchunk;
	const int pend = min(npix, pbeg + pchunk);
	for (long e = e0 + blockIdx.x; e < e0 + n; e += gridDim.x)
	{
		if (e_class != NULL && e_class[e] != want_class) continue;
		float ws = Wsum[e];
		if (ws == 0.f) continue;
		for (int p = pbeg + threadIdx.x; p < pend; p += blockDim.x)
		{
		XFLOAT Fweight = Q[(size_t)e_part[e]*ldp2 + p] * ws;
		if (!(Fweight > (XFLOAT)0.0)) continue;
		XFLOAT real = Un[(size_t)(e - e0)*ldk + p];
		XFLOAT imag = Un[(size_t)(e - e0)*ldk + npix + p];
		const XFLOAT *eu = eulers_f + (size_t)e_orient[e]*9;
		int x = pxb[p], y = pyb[p];
		XFLOAT xp = (eu[0] * x + eu[1] * y ) * padding_factor;
		XFLOAT yp = (eu[3] * x + eu[4] * y ) * padding_factor;
		XFLOAT zp = (eu[6] * x + eu[7] * y ) * padding_factor;
		int max_r2_vol = max_r2 * padding_factor * padding_factor;
		if ( ( xp * xp + yp * yp  + zp * zp ) > max_r2_vol) continue;
		if (xp < (XFLOAT) 0.0) { xp = -xp; yp = -yp; zp = -zp; imag = -imag; }
		int x0 = floorf(xp); XFLOAT fx = xp - x0; int x1 = x0 + 1;
		int y0 = floorf(yp); XFLOAT fy = yp - y0; y0 -= mdl_inity; int y1 = y0 + 1;
		int z0 = floorf(zp); XFLOAT fz = zp - z0; z0 -= mdl_initz; int z1 = z0 + 1;
		XFLOAT mfx = (XFLOAT)1.0 - fx, mfy = (XFLOAT)1.0 - fy, mfz = (XFLOAT)1.0 - fz;
		size_t xy = (size_t)mdl_x * mdl_y;
		#define FAST_BP_ADD2(zz, yy, xx, dd) { size_t ii = (size_t)(zz) * xy + (size_t)(yy) * mdl_x + (xx); \
			atomicAdd(&g_model_real[ii], (dd) * real); atomicAdd(&g_model_imag[ii], (dd) * imag); atomicAdd(&g_model_weight[ii], (dd) * Fweight); }
		FAST_BP_ADD2(z0, y0, x0, mfz * mfy * mfx);
		FAST_BP_ADD2(z0, y0, x1, mfz * mfy *  fx);
		FAST_BP_ADD2(z0, y1, x0, mfz *  fy * mfx);
		FAST_BP_ADD2(z0, y1, x1, mfz *  fy *  fx);
		if (mdl_z > 1) {
		FAST_BP_ADD2(z1, y0, x0,  fz * mfy * mfx);
		FAST_BP_ADD2(z1, y0, x1,  fz * mfy *  fx);
		FAST_BP_ADD2(z1, y1, x0,  fz *  fy * mfx);
		FAST_BP_ADD2(z1, y1, x1,  fz *  fy *  fx);
		}
		}
		#undef FAST_BP_ADD2
	}
}


// Subset backprojection with shared-memory aggregation. One block per (particle, group of PG pixels from a 4x4 pixel
// tile): the particle's slices have similar orientations, so a pixel tile splats into a compact set of voxels.
// Contributions are summed in a shared-memory hash table (voxel index -> real, imag, weight) and every distinct voxel
// is then added to the global arrays once. Same contributions as subset_backproject, only the summation order differs.
// If the table overflows (very broad posteriors), contributions go straight to global memory.
template <int TBITS, bool GROUPED = false>
__global__ void subset_backproject_hash(
		const float * __restrict__ Un, int ldk, const float * __restrict__ Wsum,
		const float * __restrict__ Q, int ldp2, const int * __restrict__ e_orient,
		const XFLOAT * __restrict__ eulers_f, const int * __restrict__ pxb, const int * __restrict__ pyb,
		const int * __restrict__ porder, int npix, int pgroup,
		const long * __restrict__ pebase, const int * __restrict__ pne, int b0, long e0,
		XFLOAT *g_model_real, XFLOAT *g_model_imag, XFLOAT *g_model_weight,
		int max_r2, XFLOAT padding_factor, unsigned mdl_x, unsigned mdl_y, int mdl_inity, int mdl_initz, int mdl_z,
		// several classes: blocks are (particle, class) groups; gpart = particle of the group (for Q), gcls = its class,
		// whose arrays are mreal/mimag/mweight[gcls] (all classes have the same dimensions)
		const int * __restrict__ gpart = NULL, const int * __restrict__ gcls = NULL,
		XFLOAT * const * __restrict__ mreal = NULL, XFLOAT * const * __restrict__ mimag = NULL, XFLOAT * const * __restrict__ mweight = NULL)
{
	if (GROUPED)
	{
		const int c = gcls[b0 + blockIdx.x];
		g_model_real = mreal[c]; g_model_imag = mimag[c]; g_model_weight = mweight[c];
	}
	constexpr int TS = 1 << TBITS;
	const int ncorner = (mdl_z > 1) ? 8 : 4;   // 2D models: single z plane
	extern __shared__ unsigned char fast_bp_smem[];
	unsigned int *keys = (unsigned int *)fast_bp_smem;
	float *vr = (float *)(keys + TS), *vi = vr + TS, *vw = vi + TS;
	for (int t = threadIdx.x; t < TS; t += blockDim.x) { keys[t] = 0xffffffffu; vr[t] = 0.f; vi[t] = 0.f; vw[t] = 0.f; }
	__syncthreads();
	const int g = b0 + blockIdx.x;
	const int b = GROUPED ? gpart[g] : g;
	const long eb = pebase[g];
	const int ne = pne[g];
	const int q0 = blockIdx.y * pgroup, q1 = min(npix, q0 + pgroup);
	const int nq = q1 - q0;
	const size_t xy = (size_t)mdl_x * mdl_y;
	const int max_r2_vol = max_r2 * padding_factor * padding_factor;
	for (long w = threadIdx.x; w < (long)ne * nq; w += blockDim.x)
	{
		const int j = w / nq;
		const int p = porder[q0 + (int)(w - (long)j * nq)];
		const long e = eb + j;
		const float ws = Wsum[e];
		if (ws == 0.f) continue;
		XFLOAT Fweight = Q[(size_t)b * ldp2 + p] * ws;
		if (!(Fweight > (XFLOAT)0.0)) continue;
		XFLOAT real = Un[(size_t)(e - e0) * ldk + p];
		XFLOAT imag = Un[(size_t)(e - e0) * ldk + npix + p];
		const XFLOAT *eu = eulers_f + (size_t)e_orient[e] * 9;
		const int x = pxb[p], y = pyb[p];
		XFLOAT xp = (eu[0] * x + eu[1] * y ) * padding_factor;
		XFLOAT yp = (eu[3] * x + eu[4] * y ) * padding_factor;
		XFLOAT zp = (eu[6] * x + eu[7] * y ) * padding_factor;
		if ( ( xp * xp + yp * yp  + zp * zp ) > max_r2_vol) continue;
		if (xp < (XFLOAT) 0.0) { xp = -xp; yp = -yp; zp = -zp; imag = -imag; }
		int x0 = floorf(xp); XFLOAT fx = xp - x0;
		int y0 = floorf(yp); XFLOAT fy = yp - y0; y0 -= mdl_inity;
		int z0 = floorf(zp); XFLOAT fz = zp - z0; z0 -= mdl_initz;
		XFLOAT mfx = (XFLOAT)1.0 - fx, mfy = (XFLOAT)1.0 - fy, mfz = (XFLOAT)1.0 - fz;
		const XFLOAT dd[8] = { mfz * mfy * mfx, mfz * mfy *  fx, mfz *  fy * mfx, mfz *  fy *  fx,
		                        fz * mfy * mfx,  fz * mfy *  fx,  fz *  fy * mfx,  fz *  fy *  fx };
		for (int c = 0; c < ncorner; c++)
		{
			const unsigned int key = (unsigned int)((size_t)(z0 + (c >> 2)) * xy + (size_t)(y0 + ((c >> 1) & 1)) * mdl_x + (x0 + (c & 1)));
			unsigned int h = (key * 2654435761u) >> (32 - TBITS);
			bool done = false;
			for (int probe = 0; probe < 16; probe++)
			{
				unsigned int kk = keys[h];
				if (kk == 0xffffffffu) kk = atomicCAS(&keys[h], 0xffffffffu, key);
				if (kk == 0xffffffffu || kk == key)
				{
					atomicAdd(&vr[h], dd[c] * real); atomicAdd(&vi[h], dd[c] * imag); atomicAdd(&vw[h], dd[c] * Fweight);
					done = true;
					break;
				}
				h = (h + 1) & (TS - 1);
			}
			if (!done)
			{
				atomicAdd(&g_model_real[key], dd[c] * real); atomicAdd(&g_model_imag[key], dd[c] * imag); atomicAdd(&g_model_weight[key], dd[c] * Fweight);
			}
		}
	}
	__syncthreads();
	for (int t = threadIdx.x; t < TS; t += blockDim.x)
	{
		const unsigned int kk = keys[t];
		if (kk != 0xffffffffu)
		{
			atomicAdd(&g_model_real[kk], vr[t]); atomicAdd(&g_model_imag[kk], vi[t]); atomicAdd(&g_model_weight[kk], vw[t]);
		}
	}
}

// ============================================================================================
//                    Cross-correlation iteration (--firstiter_cc / --always_cc)
// ============================================================================================
// Coarse: diff2 = -num/(norm * sqrt(den)); per particle arg-min (first in RELION hidden order) -> single significant sample
__global__ void cc_coarse_argmin(
		const float * __restrict__ D, int ldo, const float * __restrict__ Amat,
		const int * __restrict__ ihid_orient, int no, int nt, float norm,
		unsigned long long * __restrict__ best)   // [b] (orderedFloat(-diff2) << 32) | (0xffffffff - ihidden)
{
	int b = blockIdx.y;
	size_t n = (size_t)no * nt;
	unsigned long long mykey = 0ull;
	for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
	{
		int t = i / no;
		int o = i - (size_t)t * no;
		float d = - D[((size_t)b*nt + t) * ldo + o] / (norm * sqrtf(Amat[(size_t)b*ldo + o]));
		unsigned int ih = (unsigned int)((size_t)ihid_orient[o] * nt + t);
		unsigned long long key = ((unsigned long long)floatToOrdered(-d) << 32) | (unsigned long long)(0xffffffffu - ih);
		if (key > mykey) mykey = key;
	}
	__shared__ unsigned long long sa[FAST_BLOCK];
	sa[threadIdx.x] = mykey;
	__syncthreads();
	for (int j = blockDim.x/2; j > 0; j >>= 1)
	{
		if (threadIdx.x < j && sa[threadIdx.x + j] > sa[threadIdx.x]) sa[threadIdx.x] = sa[threadIdx.x + j];
		__syncthreads();
	}
	if (threadIdx.x == 0) atomicMax(&best[b], sa[0]);
}

__global__ void cc_coarse_mask(
		const unsigned long long * __restrict__ best, size_t hidden_size, int B,
		unsigned char * __restrict__ mask, unsigned int * __restrict__ count)
{
	int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= B) return;
	unsigned int ih = 0xffffffffu - (unsigned int)(best[b] & 0xffffffffull);
	mask[(size_t)b * hidden_size + ih] = 1;
	count[b] = 1;
}

// Fine (subset layout): diff2 = -num/sqrt(den) for valid samples; arg-min per particle
__global__ void subset_cc_argmin(
		const float * __restrict__ D, const long * __restrict__ seg, const int * __restrict__ ne, const long * __restrict__ ebase,
		const float * __restrict__ A, const unsigned int * __restrict__ tcbits, const int * __restrict__ e_ocpos, int nw,
		int nt, int ntr, unsigned long long * __restrict__ best)   // key: (orderedFloat(-diff2) << 32) | (0xffffffff - local index i)
{
	int b = blockIdx.y;
	long n = (long)ne[b] * nt;
	const float *Db = D + seg[b];
	unsigned long long mykey = 0ull;
	for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x)
	{
		int t = i / ne[b];
		int el = i - (long)t * ne[b];
		long e = ebase[b] + el;
		int tc = t / ntr;
		unsigned int bits = tcbits[(size_t)e_ocpos[e] * nw + (tc >> 5)];
		if ((bits >> (tc & 31)) & 1u)
		{
			float d = - Db[i] / sqrtf(A[e]);
			unsigned long long key = ((unsigned long long)floatToOrdered(-d) << 32) | (unsigned long long)(0xffffffffu - (unsigned int)i);
			if (key > mykey) mykey = key;
		}
	}
	__shared__ unsigned long long sa[FAST_BLOCK];
	sa[threadIdx.x] = mykey;
	__syncthreads();
	for (int j = blockDim.x/2; j > 0; j >>= 1)
	{
		if (threadIdx.x < j && sa[threadIdx.x + j] > sa[threadIdx.x]) sa[threadIdx.x] = sa[threadIdx.x + j];
		__syncthreads();
	}
	if (threadIdx.x == 0) atomicMax(&best[b], sa[0]);
}

// One-hot weights at the arg-min, Wsum per entry
__global__ void subset_cc_onehot(
		float * __restrict__ D, const long * __restrict__ seg, const int * __restrict__ ne, const long * __restrict__ ebase,
		int nt, const unsigned long long * __restrict__ best, float * __restrict__ Wsum)
{
	int b = blockIdx.y;
	int n_e = ne[b];
	float *Db = D + seg[b];
	long ibest = (long)(0xffffffffu - (unsigned int)(best[b] & 0xffffffffull));
	for (int el = blockIdx.x * blockDim.x + threadIdx.x; el < n_e; el += gridDim.x * blockDim.x)
	{
		float ws = 0.f;
		for (int t = 0; t < nt; t++)
		{
			long i = el + (long)t * n_e;
			float w = (i == ibest) ? 1.f : 0.f;
			Db[i] = w;
			ws += w;
		}
		Wsum[ebase[b] + el] = ws;
	}
}

// ============================================================================================
// Batched image preparation (replicates the per-image GPU work of getFourierTransformsAndCtfs:
// TranslateAndNormCorrect, softMaskBackgroundValue + cosineFilter (zero mask), runCenterFFT,
// forward FFT, 1/N^2 scaling, windowFourierTransform2 and powerClass). Pixel arithmetic identical.
// ============================================================================================

// T[b] (zero-initialised) <- integer translation of raw[b] * normcorr[b]   (cuda_kernel_translate2D)
__global__ void prep_translate(const float * __restrict__ raw, float * __restrict__ T, int N,
		const int * __restrict__ dx, const int * __restrict__ dy, const float * __restrict__ normc)
{
	int b = blockIdx.y;
	int NN = N * N;
	int pixel = blockIdx.x * blockDim.x + threadIdx.x;
	if (pixel >= NN) return;
	int x = pixel % N;
	int y = (pixel - x) / N;
	int xp = x + dx[b], yp = y + dy[b];
	if (yp >= 0 && xp >= 0 && yp < N && xp < N)
	{
		float v = raw[(size_t)b * NN + pixel];
		float nc = normc[b];
		if (nc != 1.f) v = v * nc;
		T[(size_t)b * NN + yp * N + xp] = v;
	}
}

// Per-image background value under the soft mask (cuda_kernel_softMaskBackgroundValue + getSumOnDevice)
template <int BS>
__global__ void prep_mask_bg(const float * __restrict__ T, int N, const float * __restrict__ radius,
		const float * __restrict__ radius_p, float cosine_width, float * __restrict__ bg)
{
	int b = blockIdx.x;
	int NN = N * N;
	const float *Tb = T + (size_t)b * NN;
	float rad = radius[b], radp = radius_p[b];
	float s = 0.f, sbg = 0.f;
	for (int texel = threadIdx.x; texel < NN; texel += BS)
	{
		int y = texel / N - N / 2;
		int x = texel % N - N / 2;
		float r = sqrt(float(x * x + y * y));
		if (r < rad) continue;
		float v = Tb[texel];
		if (r > radp) { s += 1.f; sbg += v; }
		else
		{
			float raisedcos = 0.5f + 0.5f * cospif((radp - r) / cosine_width);
			s += raisedcos; sbg += raisedcos * v;
		}
	}
	__shared__ float ss[BS], ssb[BS];
	ss[threadIdx.x] = s; ssb[threadIdx.x] = sbg;
	__syncthreads();
	for (int j = BS / 2; j > 0; j >>= 1)
	{
		if (threadIdx.x < j) { ss[threadIdx.x] += ss[threadIdx.x + j]; ssb[threadIdx.x] += ssb[threadIdx.x + j]; }
		__syncthreads();
	}
	if (threadIdx.x == 0) bg[b] = (float)((double)ssb[0] / (double)ss[0]);
}

// A[b] = centred(T[b]) (unmasked), M[b] = centred(softmask(T[b])) (cuda_kernel_cosineFilter + centerFFT_2D)
__global__ void prep_mask_center(const float * __restrict__ T, float * __restrict__ A, float * __restrict__ M, int N,
		const float * __restrict__ radius, const float * __restrict__ radius_p, float cosine_width, const float * __restrict__ bg)
{
	int b = blockIdx.y;
	int NN = N * N;
	int texel = blockIdx.x * blockDim.x + threadIdx.x;
	if (texel >= NN) return;
	int yy = texel / N, xx = texel % N;
	int dst = ((yy + N / 2) % N) * N + ((xx + N / 2) % N);
	float v = T[(size_t)b * NN + texel];
	A[(size_t)b * NN + dst] = v;
	int y = yy - N / 2, x = xx - N / 2;
	float r = sqrt(float(x * x + y * y));
	float rad = radius[b], radp = radius_p[b], defVal = bg[b];
	if (r < rad) { }
	else if (r > radp) v = defVal;
	else
	{
		float raisedcos = 0.5f + 0.5f * cospif((radp - r) / cosine_width);
		v = v * (1 - raisedcos) + defVal * raisedcos;
	}
	M[(size_t)b * NN + dst] = v;
}

// Scale by 1/N^2 and window the (N x N/2+1) FFT to (C x C/2+1)   (windowFourierTransform2, oX < iX)
__global__ void prep_window(const float2 * __restrict__ F, float2 * __restrict__ W, int N, int C, float scale)
{
	int b = blockIdx.y;
	int iX = N / 2 + 1, oX = C / 2 + 1;
	int n = blockIdx.x * blockDim.x + threadIdx.x;
	if (n >= oX * C) return;
	int i = n / oX, jp = n % oX;
	int ip = i < oX ? i : i - C;
	float2 v = F[(size_t)b * iX * N + (size_t)(ip < 0 ? ip + N : ip) * iX + jp];
	v.x *= scale; v.y *= scale;
	W[(size_t)b * oX * C + n] = v;
}

// Power spectrum of the scaled full FFT (cuda_kernel_powerClass<false>) ; spec[b*(S+1)+S] = highres Xi2
template <int BS>
__global__ void prep_power(const float2 * __restrict__ F, int N, float scale, int S, int res_limit, float * __restrict__ spec)
{
	int b = blockIdx.y;
	int xdim = N / 2 + 1, ydim = N;
	int image_size = xdim * ydim;
	__shared__ float sx[BS];
	sx[threadIdx.x] = 0.f;
	int voxel = threadIdx.x + blockIdx.x * BS;
	if (voxel < image_size)
	{
		int x = voxel % xdim;
		int y = (voxel - x) / xdim;
		y = (y < xdim) ? y : y - ydim;
		int d = x * x + y * y;
		bool coords_in_range = !(x == 0 && y < 0.f);
		int ires = __float2int_rn(sqrtf((float)d));
		if ((ires > 0.f) && (ires < S) && coords_in_range)
		{
			float2 v = F[(size_t)b * image_size + voxel];
			v.x *= scale; v.y *= scale;
			float normFaux = v.x * v.x + v.y * v.y;
			atomicAdd(&spec[(size_t)b * (S + 1) + ires], normFaux);
			if (ires >= res_limit) sx[threadIdx.x] = normFaux;
		}
	}
	__syncthreads();
	for (int j = BS / 2; j > 0; j /= 2)
	{
		if (threadIdx.x < j) sx[threadIdx.x] += sx[threadIdx.x + j];
		__syncthreads();
	}
	if (threadIdx.x == 0) atomicAdd(&spec[(size_t)b * (S + 1) + S], sx[0]);
}

} // namespace FastKernels

#endif
