/*
 * GPU engine of relion_run_motioncorr_fast. Implements, on the GPU, the steps of RELION's own motion
 * correction (MotioncorrRunner::executeOwnMotionCorrection): EER rendering, gain, hot pixels, power
 * spectrum, global and patch alignment (alignPatch), dose weighting and the motion-corrected sum.
 * All arithmetic follows the CPU code; FFTs use cuFFT (single precision, like the CPU code).
 */
#include "src/acc/cuda/cuda_motioncorr_fast.h"
#include <cuda_runtime.h>
#include <cufft.h>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <iostream>
#include <sstream>

namespace FastMC
{

#define MC_CHECK(x) do { cudaError_t e__ = (x); if (e__ != cudaSuccess) { \
	std::ostringstream os__; os__ << "CUDA error " << cudaGetErrorString(e__) << " at " << __FILE__ << ":" << __LINE__; \
	E->last_error = os__.str(); return false; } } while(0)
#define MC_CUFFT(x) do { cufftResult r__ = (x); if (r__ != CUFFT_SUCCESS) { \
	std::ostringstream os__; os__ << "cuFFT error " << (int)r__ << " at " << __FILE__ << ":" << __LINE__; \
	E->last_error = os__.str(); return false; } } while(0)

struct Buf
{
	void *p = NULL; size_t bytes = 0;
	bool ensure(size_t n)
	{
		if (n <= bytes) return true;
		if (p) cudaFree(p);
		p = NULL; bytes = 0;
		if (cudaMalloc(&p, n) != cudaSuccess) { cudaGetLastError(); return false; }
		bytes = n;
		return true;
	}
	void release() { if (p) cudaFree(p); p = NULL; bytes = 0; }
	~Buf() { release(); }
	template <typename T> T* as() { return (T*)p; }
};

struct Plan
{
	cufftHandle h = 0; int key[4] = {0, 0, 0, 0}; cufftType type = CUFFT_R2C;
	// rpitch: row pitch of the real data (0: nx; 2*(nx/2+1) for in-place transforms)
	bool get(int ny, int nx, int batch, cufftType t, cudaStream_t st, int rpitch = 0)
	{
		if (rpitch <= 0) rpitch = nx;
		if (h && key[0] == ny && key[1] == nx && key[2] == batch && key[3] == rpitch && type == t) return true;
		if (h) cufftDestroy(h);
		h = 0;
		int n[2] = {ny, nx};
		int nfx = nx / 2 + 1;
		int inembed_r[2] = {ny, rpitch}, inembed_c[2] = {ny, nfx};
		cufftResult r;
		if (t == CUFFT_R2C) r = cufftPlanMany(&h, 2, n, inembed_r, 1, ny * rpitch, inembed_c, 1, ny * nfx, CUFFT_R2C, batch);
		else r = cufftPlanMany(&h, 2, n, inembed_c, 1, ny * nfx, inembed_r, 1, ny * rpitch, CUFFT_C2R, batch);
		if (r != CUFFT_SUCCESS) { h = 0; return false; }
		cufftSetStream(h, st);
		key[0] = ny; key[1] = nx; key[2] = batch; key[3] = rpitch; type = t;
		return true;
	}
	void release() { if (h) cufftDestroy(h); h = 0; key[0] = 0; }
	~Plan() { if (h) cufftDestroy(h); }
};

struct Impl
{
	cudaStream_t st = 0;
	Buf raw, fstart, fsize, fvalid, fout, cbase, table, cstart, nused, rawlist;      // EER
	Buf gain, frames, F, sum, red, bad, badlist, hp;
	Buf ref, cc, ccr, peaks, weight;           // alignment
	Buf pimg, pF, pref, pcc, pccr, ppeaks;     // patches
	Buf ps, psF, psC, psS, psQ, psQF;          // power spectrum
	Buf coef, Fbin, tabs, Fc, pFc;
	Plan pR2C, pC2R, ccC2R, ppR2C, ppC2R, psR2C, psC2R, psR2Cq, psC2Rq;
	bool gain_ok = false;
	int gnx = 0, gny = 0;
};

// ---------------------------------------------------------------------------------------------
// EER
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ unsigned int load32(const unsigned char *b, long long byte)
{
	return (unsigned int)b[byte] | ((unsigned int)b[byte + 1] << 8) | ((unsigned int)b[byte + 2] << 16) | ((unsigned int)b[byte + 3] << 24);
}

__device__ __forceinline__ void eer_place(float *img, unsigned int pos, unsigned char sym, int width, int up)
{
	int x, y, w;
	if (width == 4096)
	{
		if (up == 2)      { x = ((pos & 4095) << 1) | ((sym & 2) >> 1); y = ((pos >> 12) << 1) | ((sym & 8) >> 3); w = 8192; }
		else if (up == 1) { x = pos & 4095; y = pos >> 12; w = 4096; }
		else              { x = (pos & 4095) >> 1; y = (pos >> 12) >> 1; w = 2048; }
	}
	else
	{
		if (up == 2) { x = ((pos & 2047) << 1) | (sym & 1); y = ((pos >> 11) << 1) | (sym >> 1); w = 4096; }
		else         { x = pos & 2047; y = pos >> 11; w = 2048; }
	}
	atomicAdd(&img[(size_t)y * w + x], 1.f);
}

// One thread per raw EER frame. render=0: only check the number of pixels; render=1: add electrons of valid frames.
__global__ void eer_decode(const unsigned char * __restrict__ buf, const long long * __restrict__ fstart, const long long * __restrict__ fsize,
		const int * __restrict__ fout, int nraw, int rle_bits, int sub_bits, unsigned int total_pixels, int width, int up,
		float *out, size_t out_stride, int *valid, int render)
{
	int f = blockIdx.x * blockDim.x + threadIdx.x;
	if (f >= nraw) return;
	int o = fout[f];
	if (o < 0) return;
	if (render && !valid[f]) return;
	float *img = out + (size_t)o * out_stride;
	long long pos = fstart[f];
	unsigned int n_pix = 0;
	if (rle_bits == 7 && (sub_bits == 4 || sub_bits == 2))
	{
		const int sb = sub_bits;
		const unsigned int smask = (sb == 4) ? 15u : 3u;
		const unsigned int sxor = (sb == 4) ? 0x0Au : 3u;
		unsigned int bit_pos = 0;
		while (true)
		{
			long long first_byte = pos + (bit_pos >> 3);
			const unsigned int chunk = load32(buf, first_byte) >> (bit_pos & 7);
			unsigned int p = chunk & 127;
			bit_pos += 7;
			n_pix += p;
			if (n_pix >= total_pixels) break;
			if (p == 127) continue;
			unsigned int s = ((chunk >> 7) & smask) ^ sxor;
			bit_pos += sb;
			if (render) eer_place(img, n_pix, (unsigned char)s, width, up);
			n_pix++;
			p = (chunk >> (7 + sb)) & 127;
			bit_pos += 7;
			n_pix += p;
			if (n_pix >= total_pixels) break;
			if (p == 127) continue;
			s = ((chunk >> (14 + sb)) & smask) ^ sxor;
			bit_pos += sb;
			if (render) eer_place(img, n_pix, (unsigned char)s, width, up);
			n_pix++;
		}
	}
	else // 8 bit RLE + 4 bit sub-pixel
	{
		const long long pos_limit = fstart[f] + fsize[f];
		while (pos < pos_limit)
		{
			unsigned int p1 = buf[pos];
			unsigned int s1 = (buf[pos + 1] & 0x0F) ^ 0x0A;
			unsigned int p2 = ((unsigned int)(buf[pos + 1] >> 4) | ((unsigned int)buf[pos + 2] << 4)) & 255;
			unsigned int s2 = (buf[pos + 2] >> 4) ^ 0x0A;
			n_pix += p1;
			if (n_pix >= total_pixels) break;
			if (p1 < 255)
			{
				if (render) eer_place(img, n_pix, (unsigned char)s1, width, up);
				n_pix++;
			}
			n_pix += p2;
			if (n_pix >= total_pixels) break;
			if (p2 < 255)
			{
				if (render) eer_place(img, n_pix, (unsigned char)s2, width, up);
				n_pix++;
			}
			pos += 3;
		}
	}
	if (!render) valid[f] = (n_pix == total_pixels) ? 1 : 0;
}

// 7-bit RLE streams (sub-pixel bits 4 or 2), decoded in parallel. A code is 7 bits (run length p) plus, when
// p < 127, sb sub-pixel bits. Every frame's bit stream is cut into chunks of EER_CHUNK bits.
//  1. eer_table7 : decodes every chunk from each possible entry offset e (0 <= e < 7 + sb: a code started in the
//                  previous chunk can overrun by at most 6 + sb bits) up to the first code starting in the next
//                  chunk; records the exit offset, the pixel advance and the number of electrons.
//  2. eer_resolve7: per frame, follows the entry offsets from chunk 0 and records each chunk's entry state; the
//                  chunk where the stream ends is decoded exactly (as EERRenderer::renderFrames, including the
//                  check that the frame has exactly width * height pixels).
//  3. eer_tiles7 : one block per (output frame, tile of raw pixels): sums the electrons of the raw frames of the
//                  group in shared memory and stores the tile. Every pixel is written once (no memset, no
//                  global atomics).
// The electrons are exactly those of EERRenderer::renderFrames.
#define EER_CHUNK 2048
struct EERWindow
{
	const unsigned int *buf32;
	unsigned long long win;
	int avail;
	size_t nw;
	unsigned int pre;
	__device__ __forceinline__ void init(const unsigned int *b, unsigned long long abs_bit)
	{
		buf32 = b;
		const size_t wi = abs_bit >> 5;
		const int sh = abs_bit & 31;
		win = (((unsigned long long)b[wi + 1] << 32) | b[wi]) >> sh;
		avail = 64 - sh;
		nw = wi + 2;
		pre = b[nw];
	}
	__device__ __forceinline__ void refill()
	{
		if (avail <= 32) { win |= (unsigned long long)pre << avail; avail += 32; nw++; pre = buf32[nw]; }
	}
	__device__ __forceinline__ unsigned int take(int n)
	{
		const unsigned int v = (unsigned int)(win & ((1ull << n) - 1));
		win >>= n; avail -= n;
		return v;
	}
};

__global__ void eer_table7(const unsigned int * __restrict__ buf32, const long long * __restrict__ fstart, const long long * __restrict__ fsize,
		const int * __restrict__ fout, const long long * __restrict__ cbase, int sb, uint2 *table, int nraw, long long total_chunks)
{
	const long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
	const int maxlen = 7 + sb;
	if (t >= total_chunks * maxlen) return;
	const long long c = t / maxlen;
	const int e = t % maxlen;
	// frame of chunk c (binary search in cbase)
	int lo = 0, hi = nraw - 1;
	while (lo < hi) { int mid = (lo + hi + 1) / 2; if (cbase[mid] <= c) lo = mid; else hi = mid - 1; }
	const int f = lo;
	const long long j = c - cbase[f];
	const unsigned long long frame_bits = (unsigned long long)fsize[f] * 8;
	const unsigned long long start = (unsigned long long)j * EER_CHUNK + e;
	unsigned long long end = (unsigned long long)(j + 1) * EER_CHUNK;
	if (end > frame_bits) end = frame_bits;
	unsigned int dpix = 0, nel = 0;
	unsigned long long pos = start;
	if (start < end)
	{
		EERWindow w;
		w.init(buf32, (unsigned long long)fstart[f] * 8 + start);
		while (pos < end)
		{
			w.refill();
			const unsigned int p = w.take(7);
			pos += 7;
			dpix += p;
			if (p == 127) continue;
			w.take(sb);
			pos += sb;
			dpix++;
			nel++;
		}
	}
	const unsigned int exit_off = (unsigned int)(pos > end ? pos - end : 0);
	table[t] = make_uint2(dpix, exit_off | (nel << 8));
}

// exact decode (with termination) from bit offset 'bit' and pixel counter 'n_pix'; returns the final state
__device__ void eer_exact7(const unsigned int *buf32, unsigned long long frame_bit0, unsigned long long bit, unsigned int &n_pix,
		int sb, unsigned int total_pixels, unsigned long long limit_bit, bool &terminated)
{
	EERWindow w;
	w.init(buf32, frame_bit0 + bit);
	terminated = false;
	while (bit < limit_bit)
	{
		w.refill();
		const unsigned int p = w.take(7);
		bit += 7;
		n_pix += p;
		if (n_pix >= total_pixels) { terminated = true; return; }
		if (p == 127) continue;
		w.take(sb);
		bit += sb;
		n_pix++;
	}
}

__global__ void eer_resolve7(const unsigned int * __restrict__ buf32, const long long * __restrict__ fstart, const long long * __restrict__ fsize,
		const int * __restrict__ fout, const long long * __restrict__ cbase, int sb, const uint2 * __restrict__ table, uint2 *cstart,
		int *nused, int *valid, int nraw, unsigned int total_pixels)
{
	const int f = blockIdx.x * blockDim.x + threadIdx.x;
	if (f >= nraw) return;
	valid[f] = 0; nused[f] = 0;
	if (fout[f] < 0) return;
	const int maxlen = 7 + sb;
	const long long nch = cbase[f + 1] - cbase[f];
	const unsigned long long frame_bit0 = (unsigned long long)fstart[f] * 8;
	const unsigned long long frame_bits = (unsigned long long)fsize[f] * 8;
	unsigned int e = 0, P = 0;
	for (long long j = 0; j < nch; j++)
	{
		cstart[cbase[f] + j] = make_uint2((unsigned int)(j * EER_CHUNK + e), P);
		const uint2 tv = table[(cbase[f] + j) * maxlen + e];
		if ((unsigned long long)P + tv.x >= total_pixels)
		{
			// the stream ends in this chunk or at the first code of the next one: decode exactly
			unsigned int n_pix = P;
			bool term;
			unsigned long long lim = (unsigned long long)(j + 1) * EER_CHUNK + maxlen;
			eer_exact7(buf32, frame_bit0, j * EER_CHUNK + e, n_pix, sb, total_pixels, lim, term);
			if (!term) return;   // corrupted frame
			nused[f] = (int)(j + 1) + 1;   // the next chunk may hold the terminating code only (no electrons)
			if (j + 1 < nch) cstart[cbase[f] + j + 1] = make_uint2((unsigned int)((j + 1) * EER_CHUNK + (tv.y & 255)), P + tv.x);
			else nused[f] = (int)(j + 1);
			valid[f] = (n_pix == total_pixels) ? 1 : 0;
			return;
		}
		P += tv.x;
		e = tv.y & 255;
	}
	// stream exhausted before width * height pixels: RELION reads on into the following bytes; treat as corrupted
	(void)frame_bits;
}

// tile of raw pixels [a, a + tw): up = 1: one raw row; up = 2: half a raw row (two output rows); up = -1: two raw rows
__global__ void eer_tiles7(const unsigned int * __restrict__ buf32, const long long * __restrict__ fstart, const long long * __restrict__ cbase,
		const uint2 * __restrict__ cstart, const int * __restrict__ nused, const int * __restrict__ valid, const int * __restrict__ rawlist,
		const int * __restrict__ rawlist_off, int sb, unsigned int total_pixels, int width, int up, float *out, size_t out_stride)
{
	extern __shared__ float tile[];
	const int o = blockIdx.y;
	const int tile_id = blockIdx.x;
	const int W = width;
	const int tw = (up == 2) ? W / 2 : ((up == -1) ? 2 * W : W);
	const int out_w = (up == 2) ? 2 * W : ((up == -1) ? W / 2 : W);
	const int tile_n = (up == 2) ? 2 * W : ((up == -1) ? W / 2 : W);   // output pixels in the tile
	const unsigned int a = (unsigned int)tile_id * tw, b = a + tw;
	const int y0 = a / W, x0 = a % W;
	for (int i = threadIdx.x; i < tile_n; i += blockDim.x) tile[i] = 0.f;
	__syncthreads();
	const unsigned int smask = (sb == 4) ? 15u : 3u, sxor = (sb == 4) ? 0x0Au : 3u;
	for (int k = rawlist_off[o] + threadIdx.x; k < rawlist_off[o + 1]; k += blockDim.x)
	{
		const int f = rawlist[k];
		if (!valid[f]) continue;
		// last chunk whose entry pixel is <= a
		long long lo = 0, hi = nused[f] - 1;
		const long long cb = cbase[f];
		while (lo < hi) { long long mid = (lo + hi + 1) / 2; if (cstart[cb + mid].y <= a) lo = mid; else hi = mid - 1; }
		const uint2 s0 = cstart[cb + lo];
		EERWindow w;
		w.init(buf32, (unsigned long long)fstart[f] * 8 + s0.x);
		unsigned int n_pix = s0.y;
		while (true)
		{
			w.refill();
			const unsigned int p = w.take(7);
			n_pix += p;
			if (n_pix >= total_pixels || n_pix >= b) break;
			if (p == 127) continue;
			const unsigned int s = (w.take(sb) & smask) ^ sxor;
			if (n_pix >= a)
			{
				int li;
				if (up == 1) li = n_pix - a;
				else if (up == 2)
				{
					const int x = n_pix % W;
					int X, Yl;
					if (W == 4096) { X = (x << 1) | ((s & 2) >> 1); Yl = (s & 8) >> 3; }
					else { X = (x << 1) | (s & 1); Yl = s >> 1; }
					li = Yl * W + (X - 2 * x0);
				}
				else li = (n_pix % W) >> 1;
				atomicAdd(&tile[li], 1.f);
			}
			n_pix++;
		}
	}
	__syncthreads();
	float *img = out + (size_t)o * out_stride;
	if (up == 1) { for (int i = threadIdx.x; i < tile_n; i += blockDim.x) img[(size_t)y0 * W + x0 + i] = tile[i]; }
	else if (up == 2)
	{
		for (int i = threadIdx.x; i < tile_n; i += blockDim.x)
		{
			const int Yl = i / W, X = 2 * x0 + (i % W);
			img[(size_t)(2 * y0 + Yl) * out_w + X] = tile[i];
		}
	}
	else { for (int i = threadIdx.x; i < tile_n; i += blockDim.x) img[(size_t)(y0 / 2) * out_w + i] = tile[i]; }
}

// ---------------------------------------------------------------------------------------------
// gain, sum, hot pixels
// ---------------------------------------------------------------------------------------------
__global__ void gain_and_sum(float *frames, int nfr, size_t npix, const float * __restrict__ gain, float *sum)
{
	size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
	if (i >= npix) return;
	float g = gain ? gain[i] : 1.f;
	float s = 0.f;
	for (int f = 0; f < nfr; f++)
	{
		float v = frames[(size_t)f * npix + i];
		if (gain) { v *= g; frames[(size_t)f * npix + i] = v; }
		s += v;
	}
	sum[i] = s;
}
// atomicAdd on doubles needs sm_60; RELION's default build (no CUDA_ARCH given) targets sm_50.
__device__ static inline void atomicAddDouble(double *address, double val)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
	atomicAdd(address, val);
#else
	unsigned long long *a = (unsigned long long *)address, old = *a, assumed;
	do {
		assumed = old;
		old = atomicCAS(a, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
	} while (assumed != old);
#endif
}
__global__ void reduce_mean(const float *a, size_t n, double *out)
{
	__shared__ double sh[256];
	double acc = 0.;
	for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) acc += a[i];
	sh[threadIdx.x] = acc; __syncthreads();
	for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s]; __syncthreads(); }
	if (threadIdx.x == 0) atomicAddDouble(out, sh[0]);
}
__global__ void reduce_var(const float *a, size_t n, double mean, double *out)
{
	__shared__ double sh[256];
	double acc = 0.;
	for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) { double d = a[i] - mean; acc += d * d; }
	sh[threadIdx.x] = acc; __syncthreads();
	for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s]; __syncthreads(); }
	if (threadIdx.x == 0) atomicAddDouble(out, sh[0]);
}
// bad = gain==0 (defect) ; hot = sum > threshold && !defect (recorded in list)
__global__ void mark_bad(const float *sum, const float *gain, size_t npix, double thr, unsigned char *bad, int *list, int *nlist, int maxlist)
{
	size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
	if (i >= npix) return;
	unsigned char b = (gain && gain[i] == 0.f) ? 1 : 0;
	if (!b && sum[i] > thr)
	{
		b = 2;
		int k = atomicAdd(nlist, 1);
		if (k < maxlist) list[k] = (int)i;
	}
	bad[i] = b;
}
__global__ void collect_bad(const unsigned char *bad, size_t npix, int *list, int *nlist, int maxlist)
{
	size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
	if (i >= npix || !bad[i]) return;
	int k = atomicAdd(nlist, 1);
	if (k < maxlist) list[k] = (int)i;
}
__device__ __forceinline__ unsigned int hash3(unsigned int a, unsigned int b, unsigned int c)
{
	unsigned int h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u ^ (c + 0x165667B1u) * 0xC2B2AE3Du;
	h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
	return h;
}
// replace bad pixels in every frame with a random good neighbour (or Gaussian noise), as executeOwnMotionCorrection
__global__ void fix_bad(float *frames, int nfr, int nx, int ny, const unsigned char *bad, const int *list, int nbad, int dmax,
		float fmean, float fstd)
{
	int k = blockIdx.x;
	int f = blockIdx.y * blockDim.x + threadIdx.x;
	if (k >= nbad || f >= nfr) return;
	int n = list[k];
	int i = n / nx, j = n % nx;
	const size_t npix = (size_t)nx * ny;
	float *fr = frames + (size_t)f * npix;
	int n_ok = 0;
	for (int dy = -dmax; dy <= dmax; dy++)
	{
		int y = i + dy; if (y < 0 || y >= ny) continue;
		for (int dx = -dmax; dx <= dmax; dx++)
		{
			int x = j + dx; if (x < 0 || x >= nx) continue;
			if (bad[(size_t)y * nx + x]) continue;
			n_ok++;
		}
	}
	unsigned int h = hash3((unsigned int)n, (unsigned int)f, 12345u);
	if (n_ok > 6)
	{
		int pick = h % n_ok, c = 0;
		for (int dy = -dmax; dy <= dmax; dy++)
		{
			int y = i + dy; if (y < 0 || y >= ny) continue;
			for (int dx = -dmax; dx <= dmax; dx++)
			{
				int x = j + dx; if (x < 0 || x >= nx) continue;
				if (bad[(size_t)y * nx + x]) continue;
				if (c == pick) { fr[(size_t)i * nx + j] = fr[(size_t)y * nx + x]; return; }
				c++;
			}
		}
	}
	else
	{
		float u1 = ((h >> 8) + 1) * (1.f / 16777217.f), u2 = (hash3(h, 7u, 99u) >> 8) * (1.f / 16777216.f);
		fr[(size_t)i * nx + j] = fmean + fstd * sqrtf(-2.f * logf(u1)) * cospif(2.f * u2);
	}
}

__global__ void scale_complex(float2 *F, size_t n, float s)
{
	size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
	if (i < n) { F[i].x *= s; F[i].y *= s; }
}

// ---------------------------------------------------------------------------------------------
// power spectrum (|sum over grouping_for_ps frames| accumulated in logical coordinates)
// ---------------------------------------------------------------------------------------------
__global__ void ps_accumulate(const float2 *F, int nfr, int nx, int ny, int grouping, float *ps)
{
	int jj = blockIdx.x * blockDim.x + threadIdx.x;  // 0..nx-1
	int ii = blockIdx.y;                              // 0..ny-1
	if (jj >= nx) return;
	const int nfx = nx / 2 + 1;
	int i = ii + (-(ny / 2)), j = jj + (-(nx / 2));   // logical (Xmipp origin)
	int fi, fj;
	if (j > 0) { fi = i; fj = j; } else { fi = -i; fj = -j; }
	int fy = (fi < 0) ? fi + ny : fi;
	if (fj >= nfx || fy < 0 || fy >= ny) { ps[(size_t)ii * nx + jj] = 0.f; return; }
	size_t idx = (size_t)fy * nfx + fj;
	size_t fstride = (size_t)ny * nfx;
	float acc = 0.f;
	for (int f0 = 0; f0 < nfr; f0 += grouping)
	{
		float re = 0.f, im = 0.f;
		for (int g = 0; g < grouping && f0 + g < nfr; g++) { float2 v = F[(size_t)(f0 + g) * fstride + idx]; re += v.x; im += v.y; }
		acc += sqrtf(re * re + im * im);
	}
	ps[(size_t)ii * nx + jj] = acc;
}
// central crop (logical coordinates) of an n x n image to m x m
__global__ void crop_center(const float *a, int n, float *b, int m)
{
	int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
	if (x >= m) return;
	int sx = x + (-(m / 2)) - (-(n / 2)), sy = y + (-(m / 2)) - (-(n / 2));
	b[(size_t)y * m + x] = a[(size_t)sy * n + sx];
}
// cropInFourierSpace
__global__ void crop_fourier(const float2 *A, int nfy, int nfx, float2 *B, int new_nfy, int new_nfx)
{
	int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
	if (x >= new_nfx) return;
	int sy = (y < new_nfy / 2) ? y : nfy - new_nfy + y;
	B[(size_t)y * new_nfx + x] = A[(size_t)sy * nfx + x];
}

// ---------------------------------------------------------------------------------------------
// alignment (alignPatch): batched over "images" (frames, or patch x group)
// F: per image ny x nfx (full patch FT, normalised); ccf images ccf_ny x ccf_nfx
// ---------------------------------------------------------------------------------------------
__global__ void ccf_weight(float *w, int ccf_nfy, int ccf_nfx, int nfy, int nfx, double scaled_B)
{
	int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
	if (x >= ccf_nfx) return;
	const int half = ccf_nfy / 2;
	const int ly = (y > half) ? (y - ccf_nfy) : y;
	double ly2 = ly * (double)ly / (nfy * (double)nfy);
	double dist2 = ly2 + x * (double)x / (nfx * (double)nfx);
	w[(size_t)y * ccf_nfx + x] = (float)exp(-2 * dist2 * scaled_B);
}
// argmax within +-range (first maximum in the CPU loop order) and neighbours for the parabolic fit
__global__ void ccf_peak(const float *icc, int ccf_ny, int ccf_nx, int range, float *peaks, int nimg_total, const int *active, int nimg)
{
	int img = blockIdx.x;
	if (!active[img / nimg]) return;
	const float *a = icc + (size_t)img * ccf_ny * ccf_nx;
	const int side = 2 * range + 1;
	float best = -3.4e38f; int bidx = 0x7fffffff;
	for (int t = threadIdx.x; t < side * side; t += blockDim.x)
	{
		int y = t / side - range, x = t % side - range;
		int iy = (y < 0) ? ccf_ny + y : y, ix = (x < 0) ? ccf_nx + x : x;
		float v = a[(size_t)iy * ccf_nx + ix];
		if (v > best || (v == best && t < bidx)) { best = v; bidx = t; }
	}
	__shared__ float sv[256]; __shared__ int si[256];
	sv[threadIdx.x] = best; si[threadIdx.x] = bidx; __syncthreads();
	for (int s = 128; s > 0; s >>= 1)
	{
		if (threadIdx.x < s)
		{
			float v2 = sv[threadIdx.x + s]; int i2 = si[threadIdx.x + s];
			if (v2 > sv[threadIdx.x] || (v2 == sv[threadIdx.x] && i2 < si[threadIdx.x])) { sv[threadIdx.x] = v2; si[threadIdx.x] = i2; }
		}
		__syncthreads();
	}
	if (threadIdx.x == 0)
	{
		int t = si[0];
		int posy = t / side - range, posx = t % side - range;
		auto wrapx = [&](int v) { return (v < 0) ? ccf_nx + v : v; };
		auto wrapy = [&](int v) { return (v < 0) ? ccf_ny + v : v; };
		float *p = peaks + (size_t)img * 7;
		p[0] = posx; p[1] = posy; p[2] = sv[0];
		p[3] = a[(size_t)wrapy(posy) * ccf_nx + wrapx(posx + 1)];
		p[4] = a[(size_t)wrapy(posy) * ccf_nx + wrapx(posx - 1)];
		p[5] = a[(size_t)wrapy(posy + 1) * ccf_nx + wrapx(posx)];
		p[6] = a[(size_t)wrapy(posy - 1) * ccf_nx + wrapx(posx)];
	}
}

// patch extraction: sum of the frames of each group over the patch region
__global__ void extract_patches(const float *frames, int nx, int ny, const int *pinfo, const int *gstart, const int *gsize, int ngroups,
		int pnx, int pny, float *out, int pg0)
{
	int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
	int pg = blockIdx.z + pg0;
	out -= (size_t)pg0 * pny * 2 * (pnx / 2 + 1);
	int p = pg / ngroups, g = pg % ngroups;
	if (x >= pnx) return;
	int xs = pinfo[4 * p], ys = pinfo[4 * p + 2];
	float s = 0.f;
	for (int f = gstart[g]; f < gstart[g] + gsize[g]; f++) s += frames[(size_t)f * nx * ny + (size_t)(ys + y) * nx + xs + x];
	const int pitch = 2 * (pnx / 2 + 1);   // in-place R2C layout
	out[((size_t)pg * pny + y) * pitch + x] = s;
}

// ---------------------------------------------------------------------------------------------
// dose weighting and motion-corrected sum
// ---------------------------------------------------------------------------------------------
__global__ void dose_weight(float2 *F, int nfr, int nfy, int nfx, const double *doses, double apix)
{
	int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
	if (x >= nfx) return;
	const int half = nfy / 2;
	int ly = (y > half) ? y - nfy : y;
	const double nfy2 = (double)nfy * nfy, nfx2 = (double)(nfx - 1) * (nfx - 1) * 4;
	const double dinv2 = (double)ly * ly / nfy2 + (double)x * x / nfx2;
	const double dinv = sqrt(dinv2) / apix;
	const double A = 0.245, B = -1.665, C = 2.81;
	const double Ne = (A * pow(dinv, B) + C) * 2;
	double sw = 0.;
	for (int f = 0; f < nfr; f++) { double w = exp(-doses[f] / Ne); sw += w * w; }
	sw = sqrt(sw);
	size_t fstride = (size_t)nfy * nfx;
	for (int f = 0; f < nfr; f++)
	{
		double w = exp(-doses[f] / Ne) / sw;
		float2 *v = &F[(size_t)f * fstride + (size_t)y * nfx + x];
		v->x = (float)(v->x * w); v->y = (float)(v->y * w);
	}
}
// realSpaceInterpolation(_ThirdOrderPolynomial): coef per frame: 12 values (x_C0..x_C5, y_C0..y_C5); has_model=0: plain sum
__global__ void interp_sum(const float *frames, int nfr, int nx, int ny, const double *coef, int has_model, float *sum)
{
	int ix = blockIdx.x * blockDim.x + threadIdx.x, iy = blockIdx.y;
	if (ix >= nx) return;
	const size_t npix = (size_t)nx * ny;
	if (!has_model)
	{
		float acc = 0.f;
		for (int f = 0; f < nfr; f++) acc += frames[(size_t)f * npix + (size_t)iy * nx + ix];
		sum[(size_t)iy * nx + ix] = acc;
		return;
	}
	const double y = (double)iy / ny - 0.5, x = (double)ix / nx - 0.5;
	float s = 0.f;
	for (int f = 0; f < nfr; f++)
	{
		const double *c = coef + 12 * f;
		double x_fitted = c[0] + (c[1] + c[2] * x) * x + (c[3] + c[4] * y + c[5] * x) * y;
		double y_fitted = c[6] + (c[7] + c[8] * x) * x + (c[9] + c[10] * y + c[11] * x) * y;
		x_fitted = ix - x_fitted; y_fitted = iy - y_fitted;
		int x0 = (int)floor(x_fitted), y0 = (int)floor(y_fitted);
		int x1 = x0 + 1, y1 = y0 + 1;
		bool valid = true;
		if (x0 < 0 || x1 < 0) { x0 = 0; valid = false; }
		if (y0 < 0 || y1 < 0) { y0 = 0; valid = false; }
		if (x1 >= nx || x0 >= nx - 1) { x0 = nx - 1; valid = false; }
		if (y1 >= ny || y0 >= ny - 1) { y0 = ny - 1; valid = false; }
		const float *fr = frames + (size_t)f * npix;
		if (!valid) { s += fr[(size_t)y0 * nx + x0]; continue; }
		const double fx = x_fitted - x0, fy = y_fitted - y0;
		const double d00 = fr[(size_t)y0 * nx + x0], d01 = fr[(size_t)y0 * nx + x1];
		const double d10 = fr[(size_t)y1 * nx + x0], d11 = fr[(size_t)y1 * nx + x1];
		const double dx0 = d00 + (d01 - d00) * fx, dx1 = d10 + (d11 - d10) * fx;
		s += (float)(dx0 + (dx1 - dx0) * fy);
	}
	sum[(size_t)iy * nx + ix] = s;
}

int findGoodSize(int request)
{
	const int good_numbers[] = {192, 216, 256, 288, 324, 384, 432, 486, 512, 576, 648, 768, 800, 864, 972, 1024,
	                            1296, 1536, 1728, 1944, 2048, 2304, 2592, 3072, 3200, 3456, 3888, 4096, 4608, 5000, 5184,
	                            6144, 6250, 6400, 6912, 7776, 8192, 9216, 10240, 12288, 12500, -1};
	for (int i = 0; good_numbers[i] != -1; i++)
		if (good_numbers[i] >= request) return good_numbers[i];
	return request;
}

// Cropped low-frequency block of the Fourier transforms (the part used by the CCF): rows y < ccf_nfy/2+1 come
// from the top of F, the others from the bottom (as the 'ly' mapping of MotioncorrRunner::alignPatch)
__global__ void ccf_crop(const float2 *F, size_t fstride, int nfy, int nfx, float2 *Fc, int ccf_nfy, int ccf_nfx)
{
	int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y, img = blockIdx.z;
	if (x >= ccf_nfx) return;
	const int half = ccf_nfy / 2;
	const int ly = (y > half) ? (y - ccf_nfy + nfy) : y;
	Fc[((size_t)img * ccf_nfy + y) * ccf_nfx + x] = F[(size_t)img * fstride + (size_t)ly * nfx + x];
}
// sin/cos tables of shiftNonSquareImageInFourierTransform (USE_TABLE), double precision; tx: nfx per image, ty: nfy per image
__global__ void shift_tables(const double *sh, int nimg, int nfx, int nfy, double2 *tx, double2 *ty)
{
	const int img = blockIdx.y;
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	const double sx = sh[2 * img], sy = sh[2 * img + 1];
	if (i < nfx)
	{
		double s, c;
		sincos(2. * M_PI * i * sx, &s, &c);
		tx[(size_t)img * nfx + i] = make_double2(c, s);
	}
	if (i < nfy)
	{
		const int ly = (i > nfy / 2) ? i - nfy : i;
		double s, c;
		sincos(2. * M_PI * ly * sy, &s, &c);
		ty[(size_t)img * nfy + i] = make_double2(c, s);
	}
}
__global__ void shift_apply(float2 *F, size_t fstride, int nfy, int nfx, const double *sh, const double2 *tx, const double2 *ty)
{
	int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y, img = blockIdx.z;
	if (x >= nfx) return;
	if (sh[2 * img] == 0. && sh[2 * img + 1] == 0.) return;
	const double2 X = tx[(size_t)img * nfx + x], Y = ty[(size_t)img * nfy + y];
	const double b = X.y * Y.x + X.x * Y.y, a = X.x * Y.x - X.y * Y.y;
	float2 *v = &F[(size_t)img * fstride + (size_t)y * nfx + x];
	const double c = v->x, d = v->y;
	const double ac = a * c, bd = b * d, ab_cd = (a + b) * (c + d);
	*v = make_float2((float)(ac - bd), (float)(ab_cd - ac - bd));
}
__global__ void ccf_ref_c(const float2 *Fc, int nimg, float2 *ref, int ccf_nfy, int ccf_nfx, const int *active)
{
	int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y, s = blockIdx.z;
	if (x >= ccf_nfx || !active[s]) return;
	const size_t plane = (size_t)ccf_nfy * ccf_nfx, o = (size_t)y * ccf_nfx + x;
	float re = 0.f, im = 0.f;
	for (int k = 0; k < nimg; k++) { float2 v = Fc[(size_t)(s * nimg + k) * plane + o]; re += v.x; im += v.y; }
	ref[(size_t)s * plane + o] = make_float2(re, im);
}
__global__ void ccf_build_c(const float2 *Fc, int nimg, const float2 *ref, const float *w, float2 *cc, int ccf_nfy, int ccf_nfx, const int *active)
{
	int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y, img = blockIdx.z;
	int s = img / nimg;
	if (x >= ccf_nfx || !active[s]) return;
	const size_t plane = (size_t)ccf_nfy * ccf_nfx, o = (size_t)y * ccf_nfx + x;
	float2 f = Fc[(size_t)img * plane + o];
	float2 r = ref[(size_t)s * plane + o];
	float ar = r.x - f.x, ai = r.y - f.y;     // (Fref - F) * conj(F) * w
	float wt = w[o];
	cc[(size_t)img * plane + o] = make_float2((ar * f.x + ai * f.y) * wt, (ai * f.x - ar * f.y) * wt);
}

// Batched MotioncorrRunner::alignPatch for nsets sets of nimg images each (set-major), size pnx x pny, Fourier data F
// (pny x (pnx/2+1) per image). The iterations work on the cropped block used by the CCF; with shift_full, the total
// shift of every image is applied to F at the end (RELION shifts F in every iteration: same result up to rounding).
bool alignBatched(FastMCEngine *E, Impl *I, float2 *F, int nsets, int nimg, int pnx, int pny, double scaled_B, double ccf_downsample,
		int max_iter, Buf &bref, Buf &bcc, Buf &bccr, Buf &bpeaks, Buf &bFc, Plan &plan, bool shift_full,
		std::vector<std::vector<double> > &xsh, std::vector<std::vector<double> > &ysh, std::vector<char> &conv,
		std::vector<std::vector<double> > &rmsds)
{
	cudaStream_t st = I->st;
	int search_range = 50;
	const double tolerance = 0.5, EPS = 1e-15;
	float ccf_requested_scale = ccf_downsample;
	if (ccf_downsample <= 0) ccf_requested_scale = sqrt(-log(1E-8) / (2 * scaled_B));
	int ccf_nx = findGoodSize(int(pnx * ccf_requested_scale)), ccf_ny = findGoodSize(int(pny * ccf_requested_scale));
	if (ccf_nx > pnx) ccf_nx = pnx;
	if (ccf_ny > pny) ccf_ny = pny;
	if (ccf_nx % 2 == 1) ccf_nx++;
	if (ccf_ny % 2 == 1) ccf_ny++;
	const int ccf_nfx = ccf_nx / 2 + 1, ccf_nfy = ccf_ny;
	const double ccf_scale_x = (double)pnx / ccf_nx, ccf_scale_y = (double)pny / ccf_ny;
	search_range /= (ccf_scale_x > ccf_scale_y) ? ccf_scale_x : ccf_scale_y;
	if (search_range * 2 + 1 > ccf_nx) search_range = ccf_nx / 2 - 1;
	if (search_range * 2 + 1 > ccf_ny) search_range = ccf_ny / 2 - 1;
	const int nfx = pnx / 2 + 1, nfy = pny;
	const size_t fstride = (size_t)nfy * nfx;
	const size_t plane = (size_t)ccf_nfy * ccf_nfx;
	const int ntot = nsets * nimg;
	const int tabn = std::max(std::max(nfx, nfy), std::max(ccf_nfx, ccf_nfy));

	if (!I->weight.ensure(plane * sizeof(float)) || !bref.ensure((size_t)nsets * plane * sizeof(float2)) ||
	    !bcc.ensure((size_t)ntot * plane * sizeof(float2)) || !bccr.ensure((size_t)ntot * ccf_ny * ccf_nx * sizeof(float)) ||
	    !bFc.ensure((size_t)ntot * plane * sizeof(float2)) ||
	    !bpeaks.ensure((size_t)ntot * 8 * sizeof(float) + (size_t)ntot * 2 * sizeof(double) + 16) ||
	    !I->tabs.ensure((size_t)ntot * 2 * tabn * sizeof(double2)))
	{ E->last_error = "out of GPU memory (alignment)"; return false; }
	float *peaks = bpeaks.as<float>();
	int *active = (int*)(peaks + (size_t)ntot * 7);   // nsets <= ntot ints fit in the ntot floats before 'shifts'
	double *shifts = (double*)(peaks + (size_t)ntot * 8);
	double2 *tx = I->tabs.as<double2>(), *ty = tx + (size_t)ntot * tabn;
	dim3 gw((ccf_nfx + 127) / 128, ccf_nfy);
	ccf_weight<<<gw, 128, 0, st>>>(I->weight.as<float>(), ccf_nfy, ccf_nfx, nfy, nfx, scaled_B);
	dim3 gcr((ccf_nfx + 127) / 128, ccf_nfy, ntot);
	ccf_crop<<<gcr, 128, 0, st>>>(F, fstride, nfy, nfx, bFc.as<float2>(), ccf_nfy, ccf_nfx);
	if (!plan.get(ccf_ny, ccf_nx, ntot, CUFFT_C2R, st)) { E->last_error = "cuFFT plan (ccf)"; return false; }

	xsh.assign(nsets, std::vector<double>(nimg, 0.)); ysh.assign(nsets, std::vector<double>(nimg, 0.));
	conv.assign(nsets, 0); rmsds.assign(nsets, std::vector<double>());
	std::vector<int> h_active(nsets, 1);
	std::vector<float> h_peaks((size_t)ntot * 7);
	std::vector<double> h_shifts((size_t)ntot * 2), h_total((size_t)ntot * 2, 0.);
	static const bool dbg = getenv("RELION_FAST_MC_DEBUG") != NULL;   // per-frame CCF peaks of the global alignment
	for (int iter = 1; iter <= max_iter; iter++)
	{
		bool any = false;
		for (int s = 0; s < nsets; s++) any = any || h_active[s];
		if (!any) break;
		MC_CHECK(cudaMemcpyAsync(active, h_active.data(), nsets * sizeof(int), cudaMemcpyHostToDevice, st));
		dim3 gr((ccf_nfx + 127) / 128, ccf_nfy, nsets);
		ccf_ref_c<<<gr, 128, 0, st>>>(bFc.as<float2>(), nimg, bref.as<float2>(), ccf_nfy, ccf_nfx, active);
		dim3 gb((ccf_nfx + 127) / 128, ccf_nfy, ntot);
		ccf_build_c<<<gb, 128, 0, st>>>(bFc.as<float2>(), nimg, bref.as<float2>(), I->weight.as<float>(), bcc.as<float2>(), ccf_nfy, ccf_nfx, active);
		MC_CUFFT(cufftExecC2R(plan.h, (cufftComplex*)bcc.p, (cufftReal*)bccr.p));
		ccf_peak<<<ntot, 256, 0, st>>>(bccr.as<float>(), ccf_ny, ccf_nx, search_range, peaks, ntot, active, nimg);
		MC_CHECK(cudaMemcpyAsync(h_peaks.data(), peaks, (size_t)ntot * 7 * sizeof(float), cudaMemcpyDeviceToHost, st));
		MC_CHECK(cudaStreamSynchronize(st));
		std::fill(h_shifts.begin(), h_shifts.end(), 0.);
		for (int s = 0; s < nsets; s++)
		{
			if (!h_active[s]) continue;
			std::vector<double> cx(nimg), cy(nimg);
			for (int k = 0; k < nimg; k++)
			{
				const float *p = &h_peaks[(size_t)(s * nimg + k) * 7];
				double posx = p[0], posy = p[1], maxval = p[2];
				double vp = p[3], vn = p[4];
				cx[k] = (std::abs(vp + vn - 2.0 * maxval) > EPS) ? posx - 0.5 * (vp - vn) / (vp + vn - 2.0 * maxval) : posx;
				vp = p[5]; vn = p[6];
				cy[k] = (std::abs(vp + vn - 2.0 * maxval) > EPS) ? posy - 0.5 * (vp - vn) / (vp + vn - 2.0 * maxval) : posy;
				cx[k] *= ccf_scale_x; cy[k] *= ccf_scale_y;
				if (dbg && nsets == 1)
					printf("DBG iter %d Frame %d: raw shift x = %g y = %g cc = %.9g interpolated x = %.9g y = %.9g\n", iter, k + 1, posx, posy, maxval, cx[k], cy[k]);
			}
			double x_sumsq = 0, y_sumsq = 0;
			for (int k = nimg - 1; k >= 0; k--)
			{
				cx[k] -= cx[0]; cy[k] -= cy[0];
				x_sumsq += cx[k] * cx[k]; y_sumsq += cy[k] * cy[k];
			}
			cx[0] = 0; cy[0] = 0;
			for (int k = 0; k < nimg; k++)
			{
				xsh[s][k] += cx[k]; ysh[s][k] += cy[k];
				h_shifts[2 * (s * nimg + k)] = -cx[k] / pnx;
				h_shifts[2 * (s * nimg + k) + 1] = -cy[k] / pny;
				h_total[2 * (s * nimg + k)] += -cx[k] / pnx;
				h_total[2 * (s * nimg + k) + 1] += -cy[k] / pny;
			}
			double rmsd = std::sqrt((x_sumsq + y_sumsq) / nimg);
			rmsds[s].push_back(rmsd);
			if (rmsd < tolerance) { conv[s] = 1; h_active[s] = 0; }
		}
		bool any_active = false;
		for (int s = 0; s < nsets; s++) any_active = any_active || h_active[s];
		if (!any_active && iter < max_iter && !shift_full) break;   // no further use of the cropped transforms
		MC_CHECK(cudaMemcpyAsync(shifts, h_shifts.data(), (size_t)ntot * 2 * sizeof(double), cudaMemcpyHostToDevice, st));
		dim3 gt((std::max(ccf_nfx, ccf_nfy) + 127) / 128, ntot);
		shift_tables<<<gt, 128, 0, st>>>(shifts, ntot, ccf_nfx, ccf_nfy, tx, ty);
		dim3 gs((ccf_nfx + 127) / 128, ccf_nfy, ntot);
		shift_apply<<<gs, 128, 0, st>>>(bFc.as<float2>(), plane, ccf_nfy, ccf_nfx, shifts, tx, ty);
		MC_CHECK(cudaGetLastError());
	}
	if (shift_full)
	{
		MC_CHECK(cudaMemcpyAsync(shifts, h_total.data(), (size_t)ntot * 2 * sizeof(double), cudaMemcpyHostToDevice, st));
		dim3 gt((std::max(nfx, nfy) + 127) / 128, ntot);
		shift_tables<<<gt, 128, 0, st>>>(shifts, ntot, nfx, nfy, tx, ty);
		dim3 gs((nfx + 127) / 128, nfy, ntot);
		shift_apply<<<gs, 128, 0, st>>>(F, fstride, nfy, nfx, shifts, tx, ty);
		MC_CHECK(cudaGetLastError());
	}
	MC_CHECK(cudaStreamSynchronize(st));
	return true;
}

} // namespace FastMC

using namespace FastMC;

FastMCEngine::FastMCEngine(int dev) : device(dev)
{
	Impl *I = new Impl();
	if (device >= 0) cudaSetDevice(device);
	cudaStreamCreate(&I->st);
	impl = I;
}
FastMCEngine::~FastMCEngine()
{
	Impl *I = (Impl*)impl;
	if (device >= 0) cudaSetDevice(device);
	cudaStreamSynchronize(I->st);
	delete I;
}

bool FastMCEngine::setGain(const float *g, int gx, int gy)
{
	FastMCEngine *E = this; Impl *I = (Impl*)impl;
	if (device >= 0) MC_CHECK(cudaSetDevice(device));
	if (!I->gain.ensure((size_t)gx * gy * sizeof(float))) { last_error = "out of GPU memory (gain)"; return false; }
	MC_CHECK(cudaMemcpy(I->gain.p, g, (size_t)gx * gy * sizeof(float), cudaMemcpyHostToDevice));
	I->gain_ok = true; I->gnx = gx; I->gny = gy;
	return true;
}

bool FastMCEngine::loadEER(const unsigned char *buf, size_t bytes, const FastMCEER &eer, const std::vector<int> &frames, int eer_grouping)
{
	FastMCEngine *E = this; Impl *I = (Impl*)impl;
	if (device >= 0) MC_CHECK(cudaSetDevice(device));
	int up = eer.upsampling;
	int w = eer.width;
	int outw = (w == 4096) ? ((up == 2) ? 8192 : (up == 1 ? 4096 : 2048)) : ((up == 2) ? 4096 : 2048);
	nx = outw; ny = outw; nframes = frames.size();
	const size_t npix = (size_t)nx * ny;
	const int nraw = eer.frame_start.size();
	// map raw frame -> output frame index (frames[] are 0-indexed group indices)
	std::vector<int> fout(nraw, -1);
	for (int k = 0; k < nframes; k++)
		for (int r = frames[k] * eer_grouping; r < (frames[k] + 1) * eer_grouping && r < nraw; r++) fout[r] = k;
	if (!I->raw.ensure(bytes + 64) || !I->fstart.ensure(nraw * sizeof(long long)) || !I->fsize.ensure(nraw * sizeof(long long)) ||
	    !I->fvalid.ensure(nraw * sizeof(int)) || !I->fout.ensure(nraw * sizeof(int)) || !I->frames.ensure(npix * nframes * sizeof(float)))
	{ last_error = "out of GPU memory (EER)"; return false; }
	cudaStream_t st = I->st;
	const bool tdbg = getenv("RELION_FAST_MC_TIMING") != NULL;
	cudaEvent_t ev[5];
	if (tdbg) { for (int i = 0; i < 5; i++) cudaEventCreate(&ev[i]); cudaEventRecord(ev[0], st); }
	MC_CHECK(cudaMemcpyAsync(I->raw.p, buf, bytes, cudaMemcpyHostToDevice, st));
	if (tdbg) cudaEventRecord(ev[1], st);
	MC_CHECK(cudaMemsetAsync(I->raw.as<unsigned char>() + bytes, 0, 64, st));
	MC_CHECK(cudaMemcpyAsync(I->fstart.p, eer.frame_start.data(), nraw * sizeof(long long), cudaMemcpyHostToDevice, st));
	MC_CHECK(cudaMemcpyAsync(I->fsize.p, eer.frame_size.data(), nraw * sizeof(long long), cudaMemcpyHostToDevice, st));
	MC_CHECK(cudaMemcpyAsync(I->fout.p, fout.data(), nraw * sizeof(int), cudaMemcpyHostToDevice, st));
	unsigned int total_pixels = (unsigned int)eer.width * eer.height;
	int tb = 32, gbk = (nraw + tb - 1) / tb;
	if (eer.rle_bits == 7 && (eer.subpixel_bits == 4 || eer.subpixel_bits == 2) && !getenv("RELION_FAST_MC_EER_SERIAL"))
	{
		const int sb = eer.subpixel_bits, maxlen = 7 + sb;
		std::vector<long long> cbase(nraw + 1, 0);
		for (int r = 0; r < nraw; r++)
			cbase[r + 1] = cbase[r] + ((fout[r] >= 0) ? (eer.frame_size[r] * 8 + EER_CHUNK - 1) / EER_CHUNK : 0);
		const long long nch = cbase[nraw];
		std::vector<int> rawlist, rawoff(nframes + 1, 0);
		for (int k = 0; k < nframes; k++)
		{
			for (int r = frames[k] * eer_grouping; r < (frames[k] + 1) * eer_grouping && r < nraw; r++) rawlist.push_back(r);
			rawoff[k + 1] = rawlist.size();
		}
		if (!I->cbase.ensure((nraw + 1) * sizeof(long long)) || !I->table.ensure(nch * maxlen * sizeof(uint2) + 8) ||
		    !I->cstart.ensure(nch * sizeof(uint2) + 8) || !I->nused.ensure(nraw * sizeof(int)) ||
		    !I->rawlist.ensure((rawlist.size() + nframes + 1) * sizeof(int)))
		{ last_error = "out of GPU memory (EER)"; return false; }
		int *d_rawlist = I->rawlist.as<int>(), *d_rawoff = d_rawlist + rawlist.size();
		MC_CHECK(cudaMemcpyAsync(I->cbase.p, cbase.data(), (nraw + 1) * sizeof(long long), cudaMemcpyHostToDevice, st));
		MC_CHECK(cudaMemcpyAsync(d_rawlist, rawlist.data(), rawlist.size() * sizeof(int), cudaMemcpyHostToDevice, st));
		MC_CHECK(cudaMemcpyAsync(d_rawoff, rawoff.data(), (nframes + 1) * sizeof(int), cudaMemcpyHostToDevice, st));
		if (tdbg) cudaEventRecord(ev[2], st);
		const long long nthr = nch * maxlen;
		eer_table7<<<(unsigned)((nthr + 255) / 256), 256, 0, st>>>(I->raw.as<unsigned int>(), I->fstart.as<long long>(), I->fsize.as<long long>(),
				I->fout.as<int>(), I->cbase.as<long long>(), sb, I->table.as<uint2>(), nraw, nch);
		eer_resolve7<<<gbk, tb, 0, st>>>(I->raw.as<unsigned int>(), I->fstart.as<long long>(), I->fsize.as<long long>(), I->fout.as<int>(),
				I->cbase.as<long long>(), sb, I->table.as<uint2>(), I->cstart.as<uint2>(), I->nused.as<int>(), I->fvalid.as<int>(), nraw, total_pixels);
		if (tdbg) cudaEventRecord(ev[3], st);
		const int W = eer.width;
		const int tw = (up == 2) ? W / 2 : ((up == -1) ? 2 * W : W);
		const int tile_n = (up == 2) ? 2 * W : ((up == -1) ? W / 2 : W);
		dim3 gt((unsigned)(total_pixels / tw), nframes);
		eer_tiles7<<<gt, 32, tile_n * sizeof(float), st>>>(I->raw.as<unsigned int>(), I->fstart.as<long long>(), I->cbase.as<long long>(),
				I->cstart.as<uint2>(), I->nused.as<int>(), I->fvalid.as<int>(), d_rawlist, d_rawoff, sb, total_pixels, W, up,
				I->frames.as<float>(), npix);
	}
	else
	{
		MC_CHECK(cudaMemsetAsync(I->frames.p, 0, npix * nframes * sizeof(float), st));
		eer_decode<<<gbk, tb, 0, st>>>(I->raw.as<unsigned char>(), I->fstart.as<long long>(), I->fsize.as<long long>(), I->fout.as<int>(), nraw,
				eer.rle_bits, eer.subpixel_bits, total_pixels, eer.width, up, I->frames.as<float>(), npix, I->fvalid.as<int>(), 0);
		eer_decode<<<gbk, tb, 0, st>>>(I->raw.as<unsigned char>(), I->fstart.as<long long>(), I->fsize.as<long long>(), I->fout.as<int>(), nraw,
				eer.rle_bits, eer.subpixel_bits, total_pixels, eer.width, up, I->frames.as<float>(), npix, I->fvalid.as<int>(), 1);
	}
	MC_CHECK(cudaGetLastError());
	std::vector<int> valid(nraw);
	MC_CHECK(cudaMemcpyAsync(valid.data(), I->fvalid.p, nraw * sizeof(int), cudaMemcpyDeviceToHost, st));
	MC_CHECK(cudaStreamSynchronize(st));
	if (tdbg)
	{
		cudaEventRecord(ev[4], st);
		cudaEventSynchronize(ev[4]);
		float a, b, c, d;
		cudaEventElapsedTime(&a, ev[0], ev[1]); cudaEventElapsedTime(&b, ev[1], ev[2]); cudaEventElapsedTime(&c, ev[2], ev[3]); cudaEventElapsedTime(&d, ev[3], ev[4]);
		cudaPointerAttributes attr;
		cudaPointerGetAttributes(&attr, buf);
		printf("loadEER timing: H2D %.1f ms (%s host memory), setup %.1f ms, table+resolve %.1f ms, render %.1f ms\n", a, attr.type == cudaMemoryTypeHost ? "pinned" : "pageable", b, c, d);
		for (int i = 0; i < 5; i++) cudaEventDestroy(ev[i]);
	}
	for (int r = 0; r < nraw; r++)
		if (fout[r] >= 0 && !valid[r])
			std::cerr << "WARNING: The number of pixels is not right in EER frame " << r + 1 << ". Probably this frame is corrupted. This frame is skipped." << std::endl;
	return true;
}

bool FastMCEngine::loadFrames(const std::vector<const float*> &fr, int fnx, int fny)
{
	FastMCEngine *E = this; Impl *I = (Impl*)impl;
	if (device >= 0) MC_CHECK(cudaSetDevice(device));
	nx = fnx; ny = fny; nframes = fr.size();
	const size_t npix = (size_t)nx * ny;
	if (!I->frames.ensure(npix * nframes * sizeof(float))) { last_error = "out of GPU memory (frames)"; return false; }
	for (int f = 0; f < nframes; f++)
		MC_CHECK(cudaMemcpyAsync(I->frames.as<float>() + (size_t)f * npix, fr[f], npix * sizeof(float), cudaMemcpyHostToDevice, I->st));
	MC_CHECK(cudaStreamSynchronize(I->st));
	return true;
}

template <typename T>
__global__ void to_float(const T *in, float *out, size_t n)
{
	size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
	if (i < n) out[i] = (float)in[i];
}

bool FastMCEngine::loadFramesTyped(const void *buf, int type, int fnx, int fny, int n)
{
	FastMCEngine *E = this; Impl *I = (Impl*)impl;
	if (device >= 0) MC_CHECK(cudaSetDevice(device));
	nx = fnx; ny = fny; nframes = n;
	const size_t npix = (size_t)nx * ny * n;
	if (!I->frames.ensure(npix * sizeof(float))) { last_error = "out of GPU memory (frames)"; return false; }
	cudaStream_t st = I->st;
	const unsigned gb = (unsigned)((npix + 255) / 256);
	if (type == 4)
		MC_CHECK(cudaMemcpyAsync(I->frames.p, buf, npix * sizeof(float), cudaMemcpyHostToDevice, st));
	else
	{
		if (!I->raw.ensure(npix * type + 64)) { last_error = "out of GPU memory (frames)"; return false; }
		MC_CHECK(cudaMemcpyAsync(I->raw.p, buf, npix * type, cudaMemcpyHostToDevice, st));
		if (type == 1) to_float<unsigned char><<<gb, 256, 0, st>>>(I->raw.as<unsigned char>(), I->frames.as<float>(), npix);
		else to_float<unsigned short><<<gb, 256, 0, st>>>(I->raw.as<unsigned short>(), I->frames.as<float>(), npix);
	}
	MC_CHECK(cudaGetLastError());
	MC_CHECK(cudaStreamSynchronize(st));
	return true;
}

bool FastMCEngine::gainAndHotPixels(bool apply_gain, bool skip_defect, int hotpixel_sigma, int d_max,
		double &mean, double &stddev, double &threshold, std::vector<int> &hot_x, std::vector<int> &hot_y)
{
	FastMCEngine *E = this; Impl *I = (Impl*)impl;
	if (device >= 0) MC_CHECK(cudaSetDevice(device));
	cudaStream_t st = I->st;
	const size_t npix = (size_t)nx * ny;
	const bool g = apply_gain && I->gain_ok;
	if (g && (I->gnx != nx || I->gny != ny)) { last_error = "gain size does not match the movie"; return false; }
	if (!I->sum.ensure(npix * sizeof(float)) || !I->red.ensure(4 * sizeof(double))) { last_error = "out of GPU memory (sum)"; return false; }
	unsigned gp = (unsigned)((npix + 255) / 256);
	gain_and_sum<<<gp, 256, 0, st>>>(I->frames.as<float>(), nframes, npix, g ? I->gain.as<float>() : NULL, I->sum.as<float>());
	hot_x.clear(); hot_y.clear();
	mean = stddev = threshold = 0.;
	if (skip_defect) { MC_CHECK(cudaStreamSynchronize(st)); return true; }
	MC_CHECK(cudaMemsetAsync(I->red.p, 0, 4 * sizeof(double), st));
	reduce_mean<<<1024, 256, 0, st>>>(I->sum.as<float>(), npix, I->red.as<double>());
	double h[2];
	MC_CHECK(cudaMemcpyAsync(h, I->red.p, sizeof(double), cudaMemcpyDeviceToHost, st));
	MC_CHECK(cudaStreamSynchronize(st));
	mean = h[0] / npix;
	reduce_var<<<1024, 256, 0, st>>>(I->sum.as<float>(), npix, mean, I->red.as<double>() + 1);
	MC_CHECK(cudaMemcpyAsync(h + 1, I->red.as<double>() + 1, sizeof(double), cudaMemcpyDeviceToHost, st));
	MC_CHECK(cudaStreamSynchronize(st));
	stddev = std::sqrt(h[1] / npix);
	threshold = mean + hotpixel_sigma * stddev;
	const int maxlist = 1 << 22;
	if (!I->bad.ensure(npix) || !I->badlist.ensure((size_t)maxlist * sizeof(int) + 2 * sizeof(int))) { last_error = "out of GPU memory (hot pixels)"; return false; }
	int *list = I->badlist.as<int>(), *cnt = list + maxlist;
	MC_CHECK(cudaMemsetAsync(cnt, 0, 2 * sizeof(int), st));
	mark_bad<<<gp, 256, 0, st>>>(I->sum.as<float>(), g ? I->gain.as<float>() : NULL, npix, threshold, I->bad.as<unsigned char>(), list, cnt, maxlist);
	int nhot = 0;
	MC_CHECK(cudaMemcpyAsync(&nhot, cnt, sizeof(int), cudaMemcpyDeviceToHost, st));
	MC_CHECK(cudaStreamSynchronize(st));
	if (nhot > maxlist) { last_error = "too many hot pixels"; return false; }
	std::vector<int> hl(nhot);
	if (nhot) MC_CHECK(cudaMemcpy(hl.data(), list, nhot * sizeof(int), cudaMemcpyDeviceToHost));
	std::sort(hl.begin(), hl.end());
	for (int k = 0; k < nhot; k++) { hot_x.push_back(hl[k] % nx); hot_y.push_back(hl[k] / nx); }
	// all bad pixels (defects from the gain and hot pixels) are replaced
	MC_CHECK(cudaMemsetAsync(cnt, 0, sizeof(int), st));
	collect_bad<<<gp, 256, 0, st>>>(I->bad.as<unsigned char>(), npix, list, cnt, maxlist);
	int nbad = 0;
	MC_CHECK(cudaMemcpyAsync(&nbad, cnt, sizeof(int), cudaMemcpyDeviceToHost, st));
	MC_CHECK(cudaStreamSynchronize(st));
	nbad = std::min(nbad, maxlist);
	if (nbad > 0)
	{
		dim3 gf(nbad, (nframes + 63) / 64);
		fix_bad<<<gf, 64, 0, st>>>(I->frames.as<float>(), nframes, nx, ny, I->bad.as<unsigned char>(), list, nbad, d_max,
				(float)(mean / nframes), (float)(stddev / nframes));
	}
	MC_CHECK(cudaGetLastError());
	MC_CHECK(cudaStreamSynchronize(st));
	return true;
}

bool FastMCEngine::forwardFFT(int out_nx, int out_ny)
{
	FastMCEngine *E = this; Impl *I = (Impl*)impl;
	if (device >= 0) MC_CHECK(cudaSetDevice(device));
	cudaStream_t st = I->st;
	const int nfx = nx / 2 + 1;
	const size_t nF = (size_t)ny * nfx * nframes;
	if (!I->F.ensure(nF * sizeof(float2))) { last_error = "out of GPU memory (FFT)"; return false; }
	if (!I->pR2C.get(ny, nx, nframes, CUFFT_R2C, st)) { last_error = "cuFFT plan (frames)"; return false; }
	MC_CUFFT(cufftExecR2C(I->pR2C.h, I->frames.as<cufftReal>(), I->F.as<cufftComplex>()));
	scale_complex<<<(unsigned)((nF + 255) / 256), 256, 0, st>>>(I->F.as<float2>(), nF, 1.f / ((float)nx * ny));
	if (out_nx > 0 && (out_nx != nx || out_ny != ny))
	{
		// early binning: cropInFourierSpace of every frame
		const int bnfx = out_nx / 2 + 1;
		const size_t nB = (size_t)out_ny * bnfx * nframes;
		if (!I->Fbin.ensure(nB * sizeof(float2))) { last_error = "out of GPU memory (binning)"; return false; }
		for (int f = 0; f < nframes; f++)
		{
			dim3 g((bnfx + 127) / 128, out_ny);
			crop_fourier<<<g, 128, 0, st>>>(I->F.as<float2>() + (size_t)f * ny * nfx, ny, nfx, I->Fbin.as<float2>() + (size_t)f * out_ny * bnfx, out_ny, bnfx);
		}
		std::swap(I->F.p, I->Fbin.p); std::swap(I->F.bytes, I->Fbin.bytes);
		nx = out_nx; ny = out_ny;
	}
	MC_CHECK(cudaGetLastError());
	return true;
}

bool FastMCEngine::powerSpectrum(int grouping_for_ps, int ps_size, double angpix, std::vector<float> &ps, double &ps_angpix)
{
	FastMCEngine *E = this; Impl *I = (Impl*)impl;
	if (device >= 0) MC_CHECK(cudaSetDevice(device));
	cudaStream_t st = I->st;
	const double target_pixel_size = 1.4;
	if (!I->ps.ensure((size_t)nx * ny * sizeof(float))) { last_error = "out of GPU memory (PS)"; return false; }
	dim3 g((nx + 127) / 128, ny);
	ps_accumulate<<<g, 128, 0, st>>>(I->F.as<float2>(), nframes, nx, ny, grouping_for_ps, I->ps.as<float>());
	// 1. Make it square (MotioncorrRunner: FFT, cropInFourierSpace, inverse FFT)
	const int sq = std::min(nx, ny);
	float *psq = I->ps.as<float>();
	if (nx != ny)
	{
		const int nfx = nx / 2 + 1, sqf = sq / 2 + 1;
		if (!I->psQF.ensure((size_t)ny * nfx * sizeof(float2) + (size_t)sq * sqf * sizeof(float2)) || !I->psQ.ensure((size_t)sq * sq * sizeof(float)))
		{ last_error = "out of GPU memory (PS)"; return false; }
		float2 *Ffull = I->psQF.as<float2>(), *Fsq = Ffull + (size_t)ny * nfx;
		if (!I->psR2Cq.get(ny, nx, 1, CUFFT_R2C, st) || !I->psC2Rq.get(sq, sq, 1, CUFFT_C2R, st)) { last_error = "cuFFT plan (PS)"; return false; }
		MC_CUFFT(cufftExecR2C(I->psR2Cq.h, I->ps.as<cufftReal>(), (cufftComplex*)Ffull));
		scale_complex<<<(unsigned)(((size_t)ny * nfx + 255) / 256), 256, 0, st>>>(Ffull, (size_t)ny * nfx, 1.f / ((float)nx * ny));
		dim3 gq((sqf + 127) / 128, sq);
		crop_fourier<<<gq, 128, 0, st>>>(Ffull, ny, nfx, Fsq, sq, sqf);
		MC_CUFFT(cufftExecC2R(I->psC2Rq.h, (cufftComplex*)Fsq, I->psQ.as<cufftReal>()));
		psq = I->psQ.as<float>();
	}
	// 2. Crop the centre to the size needed for target_pixel_size
	ps_angpix = angpix;
	int nx_needed = sq;
	if (ps_angpix < target_pixel_size)
	{
		nx_needed = (int)ceil(sq * ps_angpix / target_pixel_size);
		nx_needed += nx_needed % 2;
		ps_angpix = sq * ps_angpix / nx_needed;
	}
	const int m = nx_needed, mf = m / 2 + 1;
	const int psf = ps_size / 2 + 1;
	if (!I->psC.ensure((size_t)m * m * sizeof(float)) || !I->psF.ensure((size_t)m * mf * sizeof(float2)) ||
	    !I->psS.ensure((size_t)ps_size * psf * sizeof(float2) + (size_t)ps_size * ps_size * sizeof(float)))
	{ last_error = "out of GPU memory (PS)"; return false; }
	dim3 gc((m + 127) / 128, m);
	crop_center<<<gc, 128, 0, st>>>(psq, sq, I->psC.as<float>(), m);
	// 3. Downsample to ps_size
	if (!I->psR2C.get(m, m, 1, CUFFT_R2C, st) || !I->psC2R.get(ps_size, ps_size, 1, CUFFT_C2R, st)) { last_error = "cuFFT plan (PS)"; return false; }
	MC_CUFFT(cufftExecR2C(I->psR2C.h, I->psC.as<cufftReal>(), I->psF.as<cufftComplex>()));
	scale_complex<<<(unsigned)(((size_t)m * mf + 255) / 256), 256, 0, st>>>(I->psF.as<float2>(), (size_t)m * mf, 1.f / ((float)m * m));
	float2 *small = I->psS.as<float2>();
	float *out = (float*)(small + (size_t)ps_size * psf);
	dim3 gf((psf + 127) / 128, ps_size);
	crop_fourier<<<gf, 128, 0, st>>>(I->psF.as<float2>(), m, mf, small, ps_size, psf);
	MC_CUFFT(cufftExecC2R(I->psC2R.h, (cufftComplex*)small, out));
	ps.resize((size_t)ps_size * ps_size);
	MC_CHECK(cudaMemcpyAsync(ps.data(), out, ps.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
	MC_CHECK(cudaStreamSynchronize(st));
	return true;
}

bool FastMCEngine::alignGlobal(double scaled_B, double ccf_downsample, int max_iter, std::vector<double> &xshifts, std::vector<double> &yshifts,
		std::vector<double> &rmsd_log, bool &converged)
{
	FastMCEngine *E = this; Impl *I = (Impl*)impl;
	if (device >= 0) MC_CHECK(cudaSetDevice(device));
	std::vector<std::vector<double> > xs, ys, rm;
	std::vector<char> conv;
	if (!alignBatched(this, I, I->F.as<float2>(), 1, nframes, nx, ny, scaled_B, ccf_downsample, max_iter,
			I->ref, I->cc, I->ccr, I->peaks, I->Fc, I->ccC2R, true, xs, ys, conv, rm)) return false;
	xshifts = xs[0]; yshifts = ys[0]; rmsd_log = rm[0]; converged = conv[0];
	return true;
}

bool FastMCEngine::toRealSpace()
{
	FastMCEngine *E = this; Impl *I = (Impl*)impl;
	if (device >= 0) MC_CHECK(cudaSetDevice(device));
	const size_t nF = (size_t)ny * (nx / 2 + 1) * nframes;
	// cuFFT C2R overwrites its input: keep F (needed for dose weighting) and transform a copy.
	// The copy lives in 'cc' (the global-alignment CCF buffer, no longer needed).
	I->ccr.release(); I->ccC2R.release();
	if (!I->cc.ensure(nF * sizeof(float2))) { last_error = "out of GPU memory (C2R)"; return false; }
	if (!I->pC2R.get(ny, nx, nframes, CUFFT_C2R, I->st)) { last_error = "cuFFT plan (frames C2R)"; return false; }
	MC_CHECK(cudaMemcpyAsync(I->cc.p, I->F.p, nF * sizeof(float2), cudaMemcpyDeviceToDevice, I->st));
	MC_CUFFT(cufftExecC2R(I->pC2R.h, I->cc.as<cufftComplex>(), I->frames.as<cufftReal>()));
	MC_CHECK(cudaStreamSynchronize(I->st));
	return true;
}

bool FastMCEngine::alignPatches(int patch_x, int patch_y, const std::vector<int> &group_start, const std::vector<int> &group_size,
		double scaled_B, double ccf_downsample, int max_iter, std::vector<FastMCPatchResult> &patches)
{
	FastMCEngine *E = this; Impl *I = (Impl*)impl;
	if (device >= 0) MC_CHECK(cudaSetDevice(device));
	cudaStream_t st = I->st;
	const int patch_nx = nx / patch_x, patch_ny = ny / patch_y;
	const int ngroups = group_start.size();
	patches.clear();
	std::vector<int> psx, psy;   // distinct patch sizes are aligned in separate batches
	for (int iy = 0; iy < patch_y; iy++)
		for (int ix = 0; ix < patch_x; ix++)
		{
			FastMCPatchResult r;
			int x_start = ix * patch_nx, y_start = iy * patch_ny;
			int x_end = x_start + patch_nx, y_end = y_start + patch_ny;
			if (x_end > nx) x_end = nx;
			if (y_end > ny) y_end = ny;
			if ((x_end - x_start) % 2 == 1) { if (x_end == nx) x_start++; else x_end--; }
			if ((y_end - y_start) % 2 == 1) { if (y_end == ny) y_start++; else y_end--; }
			r.x_start = x_start; r.x_end = x_end; r.y_start = y_start; r.y_end = y_end;
			r.x_center = (x_start + x_end - 1) / 2; r.y_center = (y_start + y_end - 1) / 2;
			r.converged = false;
			patches.push_back(r);
		}
	const int np = patches.size();
	std::vector<char> done(np, 0);
	// The CCF buffers of the global alignment are not needed any more
	I->cc.release(); I->ccr.release(); I->ref.release();
	for (int p0 = 0; p0 < np; p0++)
	{
		if (done[p0]) continue;
		const int pnx = patches[p0].x_end - patches[p0].x_start, pny = patches[p0].y_end - patches[p0].y_start;
		std::vector<int> ids;
		for (int p = p0; p < np; p++)
			if (!done[p] && patches[p].x_end - patches[p].x_start == pnx && patches[p].y_end - patches[p].y_start == pny) { ids.push_back(p); done[p] = 1; }
		const int pnfx = pnx / 2 + 1;
		const size_t per_img = (size_t)pny * pnfx * sizeof(float2);
		// patches per chunk, limited by free GPU memory (keep 1 GB spare)
		size_t freeb = 0, totb = 0;
		cudaMemGetInfo(&freeb, &totb);
		freeb += I->pF.bytes;
		const size_t usable = (freeb > ((size_t)1 << 30)) ? freeb - ((size_t)1 << 30) : 0;
		int chunk = (int)std::min<size_t>(ids.size(), usable / (per_img * ngroups * 3 / 2 + 1));
		if (chunk < 1) { last_error = "out of GPU memory (patches)"; return false; }
		for (size_t c0 = 0; c0 < ids.size(); c0 += chunk)
		{
			const int nc = std::min<int>(chunk, ids.size() - c0);
			const int ntot = nc * ngroups;
			std::vector<int> pinfo(4 * nc);
			for (int k = 0; k < nc; k++)
			{
				const FastMCPatchResult &r = patches[ids[c0 + k]];
				pinfo[4*k] = r.x_start; pinfo[4*k+1] = r.x_end; pinfo[4*k+2] = r.y_start; pinfo[4*k+3] = r.y_end;
			}
			if (!I->pF.ensure((size_t)ntot * per_img) || !I->coef.ensure((4 * nc + 2 * ngroups) * sizeof(int)))
			{ last_error = "out of GPU memory (patches)"; return false; }
			int *d_pinfo = I->coef.as<int>(), *d_gs = d_pinfo + 4 * nc, *d_gz = d_gs + ngroups;
			MC_CHECK(cudaMemcpyAsync(d_pinfo, pinfo.data(), 4 * nc * sizeof(int), cudaMemcpyHostToDevice, st));
			MC_CHECK(cudaMemcpyAsync(d_gs, group_start.data(), ngroups * sizeof(int), cudaMemcpyHostToDevice, st));
			MC_CHECK(cudaMemcpyAsync(d_gz, group_size.data(), ngroups * sizeof(int), cudaMemcpyHostToDevice, st));
			dim3 ge((pnx + 127) / 128, pny, ntot);
			extract_patches<<<ge, 128, 0, st>>>(I->frames.as<float>(), nx, ny, d_pinfo, d_gs, d_gz, ngroups, pnx, pny, I->pF.as<float>(), 0);
			if (!I->ppR2C.get(pny, pnx, ntot, CUFFT_R2C, st, 2 * pnfx)) { last_error = "cuFFT plan (patches)"; return false; }
			MC_CUFFT(cufftExecR2C(I->ppR2C.h, I->pF.as<cufftReal>(), I->pF.as<cufftComplex>()));
			const size_t npF = (size_t)ntot * pny * pnfx;
			scale_complex<<<(unsigned)((npF + 255) / 256), 256, 0, st>>>(I->pF.as<float2>(), npF, 1.f / ((float)pnx * pny));
			MC_CHECK(cudaGetLastError());
			std::vector<std::vector<double> > xs, ys, rm;
			std::vector<char> conv;
			if (!alignBatched(this, I, I->pF.as<float2>(), nc, ngroups, pnx, pny, scaled_B, ccf_downsample, max_iter,
					I->pref, I->pcc, I->pccr, I->ppeaks, I->pFc, I->ppC2R, false, xs, ys, conv, rm)) return false;
			for (int k = 0; k < nc; k++)
			{
				FastMCPatchResult &r = patches[ids[c0 + k]];
				r.xshifts = xs[k]; r.yshifts = ys[k]; r.converged = conv[k]; r.rmsd = rm[k];
			}
		}
	}
	return true;
}

bool FastMCEngine::doseWeightToReal(const std::vector<double> &doses, double apix)
{
	FastMCEngine *E = this; Impl *I = (Impl*)impl;
	if (device >= 0) MC_CHECK(cudaSetDevice(device));
	cudaStream_t st = I->st;
	const int nfx = nx / 2 + 1;
	if (!I->coef.ensure((size_t)nframes * sizeof(double))) { last_error = "out of GPU memory"; return false; }
	MC_CHECK(cudaMemcpyAsync(I->coef.p, doses.data(), nframes * sizeof(double), cudaMemcpyHostToDevice, st));
	dim3 g((nfx + 127) / 128, ny);
	dose_weight<<<g, 128, 0, st>>>(I->F.as<float2>(), nframes, ny, nfx, I->coef.as<double>(), apix);
	if (!I->pC2R.get(ny, nx, nframes, CUFFT_C2R, st)) { last_error = "cuFFT plan (frames C2R)"; return false; }
	MC_CUFFT(cufftExecC2R(I->pC2R.h, I->F.as<cufftComplex>(), I->frames.as<cufftReal>()));
	MC_CHECK(cudaGetLastError());
	return true;
}

bool FastMCEngine::realSpaceSum(const std::vector<double> &coeffX, const std::vector<double> &coeffY, std::vector<float> &out)
{
	FastMCEngine *E = this; Impl *I = (Impl*)impl;
	if (device >= 0) MC_CHECK(cudaSetDevice(device));
	cudaStream_t st = I->st;
	const bool has_model = coeffX.size() == 18 && coeffY.size() == 18;
	std::vector<double> c((size_t)12 * nframes, 0.);
	if (has_model)
		for (int f = 0; f < nframes; f++)
		{
			const double z = f, z2 = (double)(f * f), z3 = z * z2;
			double *cc = &c[12 * f];
			for (int k = 0; k < 6; k++)
			{
				cc[k]     = coeffX[3*k] * z + coeffX[3*k+1] * z2 + coeffX[3*k+2] * z3;
				cc[6 + k] = coeffY[3*k] * z + coeffY[3*k+1] * z2 + coeffY[3*k+2] * z3;
			}
		}
	if (!I->coef.ensure(c.size() * sizeof(double)) || !I->sum.ensure((size_t)nx * ny * sizeof(float))) { last_error = "out of GPU memory"; return false; }
	MC_CHECK(cudaMemcpyAsync(I->coef.p, c.data(), c.size() * sizeof(double), cudaMemcpyHostToDevice, st));
	dim3 gi((nx + 127) / 128, ny);
	interp_sum<<<gi, 128, 0, st>>>(I->frames.as<float>(), nframes, nx, ny, I->coef.as<double>(), has_model ? 1 : 0, I->sum.as<float>());
	out.resize((size_t)nx * ny);
	MC_CHECK(cudaMemcpyAsync(out.data(), I->sum.p, out.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
	MC_CHECK(cudaStreamSynchronize(st));
	return true;
}

void FastMCEngine::releaseMemory()
{
	Impl *I = (Impl*)impl;
	if (device >= 0) cudaSetDevice(device);
	cudaStreamSynchronize(I->st);
	Buf *bufs[] = {&I->raw, &I->frames, &I->F, &I->cc, &I->ccr, &I->ref, &I->pF, &I->pcc, &I->pccr, &I->pref, &I->Fbin,
	               &I->Fc, &I->pFc, &I->table, &I->cstart, &I->tabs, &I->sum, &I->ps, &I->psC, &I->psF, &I->psS, &I->psQ, &I->psQF,
	               &I->bad, &I->badlist};
	for (Buf *b : bufs) b->release();
	Plan *plans[] = {&I->pR2C, &I->pC2R, &I->ccC2R, &I->ppR2C, &I->ppC2R, &I->psR2C, &I->psC2R, &I->psR2Cq, &I->psC2Rq};
	for (Plan *p : plans) p->release();
}

void FastMCEngine::sync()
{
	Impl *I = (Impl*)impl;
	if (device >= 0) cudaSetDevice(device);
	cudaStreamSynchronize(I->st);
}

int fastMCDeviceCount(std::string *error)
{
	int n = 0;
	cudaError_t e = cudaGetDeviceCount(&n);
	if (e != cudaSuccess)
	{
		if (error) *error = std::string(cudaGetErrorName(e)) + ": " + cudaGetErrorString(e);
		cudaGetLastError();
		return 0;
	}
	return n;
}
std::string fastMCDeviceBusId(int device)
{
	char id[64] = {0};
	if (cudaDeviceGetPCIBusId(id, sizeof(id), device) != cudaSuccess) { cudaGetLastError(); return "dev" + std::to_string(device); }
	std::string s(id);
	for (auto &c : s) if (c == ':' || c == '.') c = '_';
	return s;
}
void *fastMCHostAlloc(size_t bytes)
{
	void *p = NULL;
	if (cudaHostAlloc(&p, bytes, cudaHostAllocPortable) != cudaSuccess) { cudaGetLastError(); return NULL; }
	return p;
}
void fastMCHostFree(void *p)
{
	if (p) cudaFreeHost(p);
}
