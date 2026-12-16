#ifndef ACC_FAST_EXPECTATION_IMPL_H_
#define ACC_FAST_EXPECTATION_IMPL_H_
/*
 * Batched ("fast") expectation step for relion_refine_fast.
 *
 * Only active when MlOptimiser::fast_mode is true (set exclusively by the relion_refine_fast(_mpi)
 * binaries). The standard binaries never enter this code.
 *
 * Structure of one batch (one MPI job of particles):
 *   Phase A (CPU threads, per particle): RELION's own getFourierTransformsAndCtfs() and
 *            precalculateShiftedImagesCtfsAndInvSigma2s() for the coarse pass.
 *   Phase B (GPU, whole batch at once): coarse pass for all particles as two GEMMs against a bank of
 *            reference projections (computed once per iteration), followed by the exponentiation,
 *            normalisation and exact (radix-select) significance thresholding of all coarse weights.
 *   Phase C (CPU threads, per particle): RELION's own fine pass and storeWeightedSums().
 *
 * The math of phase B is identical to RELION's getAllSquaredDifferencesCoarse() +
 * convertAllSquaredDifferencesToWeights(ipass=0); see fast_kernels.cuh.
 */

#include <omp.h>
#include <cublas_v2.h>
#include <cufft.h>
#include <chrono>
#include <array>
#include <algorithm>
#include "src/acc/cuda/cuda_kernels/fast_kernels.cuh"
#include "src/acc/cuda/cuda_fast_expectation.h"

#define FAST_CUDA_CHECK(x) do { cudaError_t e__ = (x); if (e__ != cudaSuccess) { \
	std::cerr << "CUDA error " << cudaGetErrorString(e__) << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
	REPORT_ERROR("fast refine: CUDA error"); } } while(0)
#define FAST_CUBLAS_CHECK(x) do { cublasStatus_t s__ = (x); if (s__ != CUBLAS_STATUS_SUCCESS) { \
	std::cerr << "cuBLAS error " << (int)s__ << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
	REPORT_ERROR("fast refine: cuBLAS error"); } } while(0)

// Defined in acc_projector_plan_impl.h (compiled in cuda_projector_plan.cu)
void getOrientations(HealpixSampling &sampling, long int idir, long int ipsi, int oversampling_order,
		std::vector<RFLOAT > &my_rot, std::vector<RFLOAT > &my_tilt, std::vector<RFLOAT > &my_psi,
		std::vector<int> &pointer_dir_nonzeroprior, std::vector<RFLOAT> &directions_prior,
		std::vector<int> &pointer_psi_nonzeroprior, std::vector<RFLOAT> &psi_prior);

namespace FastRefine
{

static inline size_t roundUp(size_t a, size_t m) { return ((a + m - 1) / m) * m; }

// Grow-only device buffer. All of them are members of the Engine (one per process) and are listed in devBufs(), so
// that all device memory of the engine can be freed at the end of every expectation step.
struct DevBuf;
static std::vector<DevBuf*> &devBufs() { static std::vector<DevBuf*> v; return v; }
static size_t devBufBytes();
static void reportAllocationFailure(size_t n)
{
	size_t fr = 0, tot = 0;
	cudaGetLastError();
	cudaMemGetInfo(&fr, &tot);
	std::cerr << " relion_refine_fast: cannot allocate " << n / 1e9 << " GB on the GPU (buffers of the fast engine "
	          << devBufBytes() / 1e9 << " GB, free " << fr / 1e9 << " of " << tot / 1e9 << " GB)" << std::endl;
}
struct DevBuf
{
	void *p = NULL;
	size_t bytes = 0;
	DevBuf() { devBufs().push_back(this); }
	~DevBuf() { std::vector<DevBuf*> &v = devBufs(); v.erase(std::remove(v.begin(), v.end(), this), v.end()); }
	DevBuf(const DevBuf &) = delete;
	DevBuf &operator=(const DevBuf &) = delete;
	void swapWith(DevBuf &o) { std::swap(p, o.p); std::swap(bytes, o.bytes); }
	void ensure(size_t n)
	{
		if (n <= bytes) return;
		if (p) FAST_CUDA_CHECK(cudaFree(p));
		p = NULL; bytes = 0;
		size_t nb = roundUp(n + n/8, 1<<20);
		cudaError_t e = cudaMalloc(&p, nb);
		if (e != cudaSuccess) { p = NULL; reportAllocationFailure(nb); FAST_CUDA_CHECK(e); }
		bytes = nb;
	}
	template<typename T> T* as() { return (T*)p; }
	void release() { if (p) cudaFree(p); p = NULL; bytes = 0; }
	// Make sure the buffer is at least n bytes but not wastefully larger (frees GPU memory when the need shrinks)
	void fit(size_t n)
	{
		if (p && bytes > n + n/2 + ((size_t)64<<20)) release();
		ensure(n);
	}
};
static size_t devBufBytes() { size_t s = 0; for (DevBuf *b : devBufs()) s += b->bytes; return s; }

// Grow-only pinned host buffer
struct PinBuf
{
	void *p = NULL;
	size_t bytes = 0;
	void ensure(size_t n)
	{
		if (n <= bytes) return;
		if (p) FAST_CUDA_CHECK(cudaFreeHost(p));
		size_t nb = roundUp(n + n/8, 1<<20);
		FAST_CUDA_CHECK(cudaMallocHost(&p, nb));
		bytes = nb;
	}
	template<typename T> T* as() { return (T*)p; }
	void release() { if (p) cudaFreeHost(p); p = NULL; bytes = 0; }
};

namespace FastHost
{
	inline float orderedToFloat(unsigned int u)
	{
		unsigned int v = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u;
		float f; memcpy(&f, &v, 4); return f;
	}
	inline float uintToFloat(unsigned int u) { float f; memcpy(&f, &u, 4); return f; }
	inline unsigned int floatBits(float f) { unsigned int u; memcpy(&u, &f, 4); return u; }
}

struct FastParticle
{
	long int part_id_sorted = 0;
	long int part_id = 0;
	OptimisationParamters *op = NULL;
	SamplingParameters sp;
	bool failed = false;
	// local searches: coarse orientations with non-zero prior
	std::vector<XFLOAT> l_rot, l_tilt, l_psi;
	std::vector<float> l_logpdf;
	std::vector<int> l_ihid, l_idir, l_ipsi, l_dirid;
	// local searches: fine entries
	std::vector<RFLOAT> f_rot, f_tilt, f_psi;
	std::vector<int> f_ocpos, f_ior;
};

class Engine
{
public:
	int device_id = -1;
	cudaStream_t stream = 0;
	cublasHandle_t cublas = NULL;
	bool use_tf32 = true;
	int verb = 0;

	// ---- per-iteration coarse setup
	int setup_iter = -1;
	long setup_counter = -1;
	bool local_mode = false;
	bool cc_mode = false;     // cross-correlation iteration (--firstiter_cc iteration 1, --always_cc)
	int csize = 0;          // coarse image size (ydim)
	int cxdim = 0, cydim = 0;
	int npix = 0;           // compact pixel count
	int ldk = 0;            // padded 2*npix
	int ldp2 = 0;           // padded npix
	int nt = 0;             // coarse translations
	int no = 0;             // total coarse orientations (all classes)
	size_t hidden_size = 0; // RELION hidden-variable size (nr_classes*nr_dir*nr_psi*nr_trans)
	std::vector<int> h_pidx, h_px, h_py;
	std::vector<int> h_ihid;          // [o] -> iorientclass
	std::vector<float> h_logpdf;
	std::vector<unsigned char> h_pdfzero;
	std::vector<float> h_tx, h_ty;
	DevBuf d_px, d_py, d_tx, d_ty, d_bankC, d_bankA, d_ihid, d_logpdf, d_pdfzero;

	// ---- batched image preparation (see fastBatchedPrep)
	cufftHandle prep_plan = 0;
	int prep_plan_N = 0, prep_plan_batch = 0;
	DevBuf d_praw, d_pT, d_pAM, d_pF, d_pW, d_pspec, d_pparam;
	PinBuf h_praw, h_pW, h_pspec, h_pparam;
	double t_bprep_meta = 0., t_bprep_gpu = 0., t_bprep_unpack = 0.;
	long n_bprep = 0;

	// ---- batch buffers
	PinBuf h_X, h_F, h_a, h_Bc, h_pdfoff, h_offzero, h_mask, h_count, h_thr;
	DevBuf d_X, d_F, d_a, d_Bc, d_pdfoff, d_offzero, d_Y, d_D, d_Amat;
	DevBuf d_minOrd, d_maxOrd, d_sum, d_argmax, d_prefix, d_prefix2, d_below, d_above, d_thr, d_hsum, d_hcnt, d_mask, d_count;

	// ---- statistics
	double t_prep = 0., t_coarse = 0., t_finish = 0., t_bank = 0., t_prep2 = 0., t_epi = 0.;
	double t_q_gft = 0., t_q_pack = 0., t_q_gft_inner = 0.;
	long bp_stat_entries = 0, bp_stat_nonzero = 0, bp_stat_particles = 0;
	long n_particles = 0;
	long n_rerouted = 0;   // particles sent to the dense route because their subset route would need too much memory

	Engine(int dev) : device_id(dev)
	{
		FAST_CUDA_CHECK(cudaSetDevice(device_id));
		FAST_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
		FAST_CUBLAS_CHECK(cublasCreate(&cublas));
		FAST_CUBLAS_CHECK(cublasSetStream(cublas, stream));
		const char *e = getenv("RELION_FAST_TF32");
		use_tf32 = (e == NULL) ? true : (atoi(e) != 0);
		readDenseEnv();
	}

	~Engine()
	{
		cudaSetDevice(device_id);
		DevBuf *bufs[] = {&d_px, &d_py, &d_tx, &d_ty, &d_bankC, &d_bankA, &d_ihid, &d_logpdf, &d_pdfzero,
				&d_X, &d_F, &d_a, &d_Bc, &d_pdfoff, &d_offzero, &d_Y, &d_D, &d_Amat,
				&d_minOrd, &d_maxOrd, &d_sum, &d_argmax, &d_prefix, &d_prefix2, &d_below, &d_above, &d_thr,
				&d_hsum, &d_hcnt, &d_mask, &d_count};
		for (DevBuf *b : bufs) b->release();
		PinBuf *pbufs[] = {&h_X, &h_F, &h_a, &h_Bc, &h_pdfoff, &h_offzero, &h_mask, &h_count, &h_thr};
		for (PinBuf *b : pbufs) b->release();
		freeTextures();
		if (cublas) cublasDestroy(cublas);
		if (stream) cudaStreamDestroy(stream);
	}

	// Free all device memory of the engine (end of every expectation step): the reconstruction gets it, and the
	// next iteration, whose sizes differ, plans with the memory that is really free (the custom allocator and the
	// dense budget are sized from the free memory at the start of every iteration; on GPUs shared by two MPI
	// processes, buffers kept from earlier iterations made both too small or too large, and 46 GB GPUs ran out)
	void releaseDeviceMemory()
	{
		cudaSetDevice(device_id);
		cudaDeviceSynchronize();
		const size_t held = devBufBytes();
		for (DevBuf *b : devBufs()) b->release();
		freeTextures();
		if (prep_plan != 0) { cufftDestroy(prep_plan); prep_plan = 0; prep_plan_N = prep_plan_batch = 0; }
		dd_n = 0; dd_cap = 0;
		setup_counter = -1; dense_counter = -1;
		mc_banks_ok = false; vmask_ok = false;
		if (dense_verb > 0 && fastVerbose())
			std::cout << " Fast refine: released " << held / 1e9 << " GB of GPU buffers" << std::endl;
	}

	// ---- complex (float2) 3D textures of the references, rebuilt every iteration
	std::vector<cudaArray_t> tex_arrays;
	std::vector<cudaTextureObject_t> tex_objs;
	void freeTextures()
	{
		for (size_t i = 0; i < tex_objs.size(); i++) cudaDestroyTextureObject(tex_objs[i]);
		for (size_t i = 0; i < tex_arrays.size(); i++) cudaFreeArray(tex_arrays[i]);
		tex_objs.clear(); tex_arrays.clear();
	}
	void buildTextures(MlOptimiser *baseMLO)
	{
		freeTextures();
		int nproj = baseMLO->mymodel.PPref.size();
		for (int i = 0; i < nproj; i++)
		{
			MultidimArray<Complex> &d = baseMLO->mymodel.PPref[i].data;
			int X = XSIZE(d), Y = YSIZE(d), Z = ZSIZE(d);
			std::vector<float2> h((size_t)X*Y*Z);
			for (size_t n = 0; n < h.size(); n++) { h[n].x = (XFLOAT)d.data[n].real; h[n].y = (XFLOAT)d.data[n].imag; }
			cudaChannelFormatDesc desc = cudaCreateChannelDesc(32, 32, 0, 0, cudaChannelFormatKindFloat);
			cudaArray_t arr;
			cudaExtent ext = make_cudaExtent(X, Y, Z);
			FAST_CUDA_CHECK(cudaMalloc3DArray(&arr, &desc, ext));
			cudaMemcpy3DParms cp = {0};
			cp.extent = ext;
			cp.kind = cudaMemcpyHostToDevice;
			cp.dstArray = arr;
			cp.srcPtr = make_cudaPitchedPtr(h.data(), X * sizeof(float2), X, Y);
			FAST_CUDA_CHECK(cudaMemcpy3D(&cp));
			struct cudaResourceDesc rd; memset(&rd, 0, sizeof(rd));
			rd.resType = cudaResourceTypeArray; rd.res.array.array = arr;
			struct cudaTextureDesc td; memset(&td, 0, sizeof(td));
			td.filterMode = cudaFilterModeLinear; td.readMode = cudaReadModeElementType; td.normalizedCoords = false;
			for (int k = 0; k < 3; k++) td.addressMode[k] = cudaAddressModeClamp;
			cudaTextureObject_t t;
			FAST_CUDA_CHECK(cudaCreateTextureObject(&t, &rd, &td, NULL));
			tex_arrays.push_back(arr); tex_objs.push_back(t);
		}
	}
	FastKernels::FastProj makeProj(MlDeviceBundle *bundle, int iclass, int xdim, int ydim)
	{
		AccProjectorKernel pk = AccProjectorKernel::makeKernel(bundle->projectors[iclass], xdim, ydim, 1, xdim-1);
		FastKernels::FastProj pj;
		pj.tex = tex_objs[iclass];
		pj.maxR2_padded = pk.maxR2_padded;
		pj.mdlInitY = pk.mdlInitY;
		pj.mdlInitZ = pk.mdlInitZ;
		pj.pad = pk.padding_factor;
		return pj;
	}

	// Called at the start of every batch: (re)builds everything that only changes per iteration.
	template <class MlClass>
	void setupIteration(MlOptimiser *baseMLO, MlClass *acc, long counter)
	{
		if (counter == setup_counter) return;
		setup_counter = counter;
		setup_iter = baseMLO->iter;

		auto t0 = std::chrono::steady_clock::now();
		FAST_CUDA_CHECK(cudaSetDevice(device_id));

		const int optics_group = 0; // all optics groups have identical sizes (checked in fastSupported)
		csize = baseMLO->image_coarse_size[optics_group];
		cxdim = csize/2 + 1;
		cydim = csize;

		// Projector kernel conventions (same as getAllSquaredDifferencesCoarse)
		MlDeviceBundle *bundle = acc->bundle;
		buildTextures(baseMLO);
		AccProjectorKernel pk0 = AccProjectorKernel::makeKernel(bundle->projectors[0], cxdim, cydim, 1, cxdim-1);
		int maxR = pk0.maxR;

		// Compact pixel list: all pixels with a non-zero inverse noise weight in the coarse pass
		h_pidx.clear(); h_px.clear(); h_py.clear();
		const int *myMresol = baseMLO->Mresol_coarse[optics_group].data;
		long nxy = (long)cxdim * cydim;
		if (NZYXSIZE(baseMLO->Mresol_coarse[optics_group]) != nxy)
			REPORT_ERROR("fast refine: unexpected Mresol_coarse size");
		cc_mode = (baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc;
		for (long n = 0; n < nxy; n++)
		{
			if (myMresol[n] > 0 || cc_mode)
			{
				int x = n % cxdim;
				int y = n / cxdim;
				if (y > maxR) y -= cydim;
				h_pidx.push_back(n);
				h_px.push_back(x);
				h_py.push_back(y);
			}
		}
		npix = h_pidx.size();
		ldk = roundUp(2*npix, 32);
		ldp2 = roundUp(npix, 32);

		// Translations (coarse, no oversampling), identical for all particles
		nt = baseMLO->sampling.NrTranslationalSamplings();
		RFLOAT my_pixel_size = baseMLO->mydata.getOpticsPixelSize(optics_group);
		int full_size = baseMLO->image_full_size[optics_group];
		h_tx.resize(nt); h_ty.resize(nt);
		std::vector<RFLOAT> ox, oy, oz;
		for (int itrans = 0; itrans < nt; itrans++)
		{
			baseMLO->sampling.getTranslationsInPixel(itrans, 0, my_pixel_size, ox, oy, oz, false);
			h_tx[itrans] = -2 * PI * ox[0] / (double)full_size;
			h_ty[itrans] = -2 * PI * oy[0] / (double)full_size;
		}

		local_mode = (baseMLO->mymodel.orientational_prior_mode != NOPRIOR);
		dense_bundle = bundle;
		d_px.ensure(npix*sizeof(int)); d_py.ensure(npix*sizeof(int));
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_px.p, h_px.data(), npix*sizeof(int), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_py.p, h_py.data(), npix*sizeof(int), cudaMemcpyHostToDevice, stream));
		d_tx.ensure(nt*sizeof(float)); d_ty.ensure(nt*sizeof(float));
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_tx.p, h_tx.data(), nt*sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_ty.p, h_ty.data(), nt*sizeof(float), cudaMemcpyHostToDevice, stream));
		if (baseMLO->mymodel.orientational_prior_mode != NOPRIOR)
			baseMLO->sampling.prepareFastDirectionCache();
		if (local_mode)
		{
			// Local searches: orientations are particle-specific (see localCoarsePass)
			no = 0;
			hidden_size = 0;
			h_ihid.clear(); h_logpdf.clear(); h_pdfzero.clear();
			class_first_c.assign(baseMLO->mymodel.nr_classes, 0);
			class_num_c.assign(baseMLO->mymodel.nr_classes, 0);
			FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
			t_bank += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
			return;
		}

		// Global (NOPRIOR) coarse orientations for all classes, in RELION's projector-plan order
		long nr_dir = baseMLO->sampling.NrDirections(0, NULL);
		long nr_psi = baseMLO->sampling.NrPsiSamplings(0, NULL);
		int nr_classes = baseMLO->mymodel.nr_classes;
		hidden_size = (size_t)nr_classes * nr_dir * nr_psi * nt;

		std::vector<RFLOAT> directions_prior, psi_prior;
		std::vector<int> pointer_dir_nonzeroprior, pointer_psi_nonzeroprior;
		Matrix2D<RFLOAT> MBL, MBR;

		h_ihid.clear(); h_logpdf.clear(); h_pdfzero.clear();
		std::vector<AccProjectorPlan> plans(nr_classes, AccProjectorPlan(bundle->allocator));
		std::vector<long> class_first(nr_classes, 0), class_num(nr_classes, 0);
		for (int iclass = 0; iclass < nr_classes; iclass++)
		{
			class_first[iclass] = h_ihid.size();
			if (baseMLO->mymodel.pdf_class[iclass] <= 0.) continue;
			plans[iclass].setup(
					baseMLO->sampling, directions_prior, psi_prior,
					pointer_dir_nonzeroprior, pointer_psi_nonzeroprior,
					NULL, baseMLO->mymodel.pdf_class, baseMLO->mymodel.pdf_direction,
					nr_dir, nr_psi, 0, nr_dir-1, 0, nr_psi-1, 0, nt-1,
					0, 1, iclass, true, !IS_NOT_INV,
					baseMLO->do_skip_align, baseMLO->do_skip_rotate,
					baseMLO->mymodel.orientational_prior_mode, MBL, MBR);
			// Replicate the plan's orientation selection to know the hidden-variable index of each
			for (long idir = 0, iorient = 0; idir < nr_dir; idir++)
				for (long ipsi = 0; ipsi < nr_psi; ipsi++, iorient++)
				{
					RFLOAT pdf = DIRECT_MULTIDIM_ELEM(baseMLO->mymodel.pdf_direction[iclass], idir);
					if (pdf > 0.)
					{
						h_ihid.push_back(iclass * nr_dir * nr_psi + iorient);
						h_logpdf.push_back((XFLOAT) log(pdf));
						h_pdfzero.push_back(0);
					}
				}
			class_num[iclass] = h_ihid.size() - class_first[iclass];
			if (class_num[iclass] != (long)plans[iclass].orientation_num)
				REPORT_ERROR("fast refine: orientation count mismatch with projector plan");
		}
		DEBUG_HANDLE_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
		no = h_ihid.size();
		class_first_c = class_first;
		class_num_c = class_num;
		dense_bundle = bundle;

		// Upload small arrays
		d_px.ensure(npix*sizeof(int)); d_py.ensure(npix*sizeof(int));
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_px.p, h_px.data(), npix*sizeof(int), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_py.p, h_py.data(), npix*sizeof(int), cudaMemcpyHostToDevice, stream));
		d_tx.ensure(nt*sizeof(float)); d_ty.ensure(nt*sizeof(float));
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_tx.p, h_tx.data(), nt*sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_ty.p, h_ty.data(), nt*sizeof(float), cudaMemcpyHostToDevice, stream));
		d_ihid.ensure(no*sizeof(int)); d_logpdf.ensure(no*sizeof(float)); d_pdfzero.ensure(no);
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_ihid.p, h_ihid.data(), no*sizeof(int), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_logpdf.p, h_logpdf.data(), no*sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_pdfzero.p, h_pdfzero.data(), no, cudaMemcpyHostToDevice, stream));

		// Projection bank
		d_bankC.ensure((size_t)no * ldk * sizeof(float));
		d_bankA.ensure((size_t)no * ldp2 * sizeof(float));
		for (int iclass = 0; iclass < nr_classes; iclass++)
		{
			if (class_num[iclass] == 0) continue;
			FastKernels::FastProj pk = makeProj(bundle, iclass, cxdim, cydim);
			FastKernels::make_projection_bank<<<std::min(class_num[iclass], 1L<<20), FAST_BLOCK, 0, stream>>>(
					pk, ~plans[iclass].eulers, d_px.as<int>(), d_py.as<int>(), npix, ldk, ldp2,
					d_bankC.as<float>() + (size_t)class_first[iclass] * ldk,
					d_bankA.as<float>() + (size_t)class_first[iclass] * ldp2, class_num[iclass]);
			FAST_CUDA_CHECK(cudaGetLastError());
		}
		FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
		plans.clear();

		t_bank += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		if (verb > 0)
			std::cout << " Fast refine: coarse bank of " << no << " orientations x " << npix << " pixels (coarse size "
			          << csize << ", " << nt << " translations)" << std::endl;
	}

	// Pack the coarse-pass inputs of one particle into the pinned staging buffers (slot ib).
	// Called from phase A worker threads.
	void packParticle(MlOptimiser *baseMLO, FastParticle &fp, int ib)
	{
		OptimisationParamters &op = *fp.op;
		long int part_id = fp.part_id;
		int optics_group = baseMLO->mydata.getOpticsGroup(part_id);
		long int group_id = baseMLO->mydata.getGroupId(part_id);

		RFLOAT scale = baseMLO->do_scale_correction ? baseMLO->mymodel.scale_correction[group_id] : 1.;
		bool ctfcorr = baseMLO->do_ctf_correction && baseMLO->refs_are_ctf_corrected;

		int exp_current_image_size = (baseMLO->strict_highres_exp > 0. || baseMLO->adaptive_oversampling > 0) ?
				baseMLO->image_coarse_size[optics_group] : baseMLO->image_current_size[optics_group];
		if (exp_current_image_size != csize)
			REPORT_ERROR("fast refine: inconsistent coarse image size");
		MultidimArray<Complex > Fimg;
		windowFourierTransform(op.Fimg[0], Fimg, exp_current_image_size);
		if (NZYXSIZE(Fimg) != (size_t)cxdim * cydim || NZYXSIZE(op.local_Minvsigma2) != (size_t)cxdim * cydim)
			REPORT_ERROR("fast refine: unexpected coarse image dimensions");

		float *Xre = h_X.as<float>() + (size_t)ib * 2 * npix;
		float *Xim = Xre + npix;
		float *F = h_F.as<float>() + (size_t)ib * npix;
		float *a = h_a.as<float>() + (size_t)ib * ldp2;
		double bsum = 0.;
		RFLOAT ccw = cc_mode ? 1. / (op.local_sqrtXi2[0] * op.local_sqrtXi2[0]) : 0.;
		for (int p = 0; p < npix; p++)
		{
			long n = h_pidx[p];
			// In the CC iteration the pixel weight is 1/Xi2 (corr_img) for all pixels and the 1/2 is absent
			RFLOAT M = cc_mode ? 2. * ccw : op.local_Minvsigma2.data[n];
			RFLOAT C = ctfcorr ? op.local_Fctf[0].data[n] : 1.;
			RFLOAT xr = Fimg.data[n].real, xi = Fimg.data[n].imag;
			if (ctfcorr && fabs(C) <= 1e-8)
			{
				// RELION: corr ~ 0, Fimg/(s*CTF) replaced by Fimg/s => contribution |s C P - C T X|^2
				xr *= C; xi *= C;
			}
			Xre[p] = xr; Xim[p] = xi;
			F[p] = cc_mode ? (M / 2.) * scale * C : M * scale * C;
			a[p] = M * scale * scale * C * C / 2.;
			bsum += M * (xr*xr + xi*xi) / 2.;
		}
		for (int p = npix; p < ldp2; p++) a[p] = 0.f;
		h_Bc.as<float>()[ib] = bsum + op.highres_Xi2_img[0] / 2.;

		// Translational priors (identical to convertAllSquaredDifferencesToWeights)
		RFLOAT my_sigma2_offset_x, my_sigma2_offset_y;
		if (baseMLO->offset_range_x > 0.)
		{
			my_sigma2_offset_x = (baseMLO->offset_range_x * baseMLO->offset_range_x) / 9.;
			my_sigma2_offset_y = (baseMLO->offset_range_y * baseMLO->offset_range_y) / 9.;
		}
		else
			my_sigma2_offset_x = my_sigma2_offset_y = baseMLO->mymodel.sigma2_offset;
		RFLOAT my_pixel_size = baseMLO->mydata.getImagePixelSize(part_id);
		RFLOAT old_offset_x = XX(op.old_offset), old_offset_y = YY(op.old_offset);
		RFLOAT myprior_x = XX(op.prior), myprior_y = YY(op.prior);
		float *pdfoff = h_pdfoff.as<float>() + (size_t)ib * nt;
		unsigned char *offzero = h_offzero.as<unsigned char>() + (size_t)ib * nt;
		for (int itrans = 0; itrans < nt; itrans++)
		{
			double pdf(0), pdf_zeros(0);
			RFLOAT offset_x = old_offset_x + baseMLO->sampling.translations_x[itrans];
			RFLOAT offset_y = old_offset_y + baseMLO->sampling.translations_y[itrans];
			double tdiff2 = 0.;
			tdiff2 += (offset_x - myprior_x) * (offset_x - myprior_x) / (-2. * my_sigma2_offset_x);
			tdiff2 += (offset_y - myprior_y) * (offset_y - myprior_y) / (-2. * my_sigma2_offset_y);
			tdiff2 *= my_pixel_size * my_pixel_size;
			if (my_sigma2_offset_x < 0.0001)
			{
				pdf_zeros = tdiff2 > 0.;
				pdf = pdf_zeros ? 0. : 1.;
			}
			else
			{
				pdf_zeros = false;
				pdf = tdiff2;
			}
			pdfoff[itrans] = (XFLOAT) pdf;
			offzero[itrans] = (pdf_zeros != 0.) ? 1 : 0;
		}
	}

	// =========================================================================================
	//                     Dense fine route (particles with broad posteriors)
	// =========================================================================================
	bool dense_enabled = true;
	long dense_threshold = 500;   // minimum number of significant coarse samples to use the dense route
	bool dense_threshold_auto = true;
	double dense_auto_fraction = 0.02;  // ... and at least this fraction of all coarse (orientation,translation) samples
	double dense_budget_gb = 16.;
	long dense_counter = -1;
	bool dense_ok = false;
	bool dense_used = false;      // something was accumulated in the slice bank this iteration
	enum { DENSE_FULL = 0, DENSE_STREAM_RESIDENT = 1, DENSE_STREAM_PERBATCH = 2 };
	int dense_mode = DENSE_FULL;
	long dense_chunk = 0;         // orientation chunk size for streaming projections
	size_t engine_reserve_bytes = 0;   // the engine's share of the GPU memory (0: unknown, use dense_budget_gb)
	MlDeviceBundle *dense_bundle = NULL;
	int fsize = 0, fxdim = 0, fydim = 0, npf = 0, ldkf = 0, ldp2f = 0, ntr = 0, ntf = 0, nor = 0, nof = 0;
	long nr_dir_c = 0, nr_psi_c = 0;
	std::vector<int> f_pidx, f_px, f_py, f_pxb, f_pyb, f_ires;
	std::vector<float> f_tx, f_ty;
	std::vector<double> f_trans_x, f_trans_y;
	std::vector<long> class_first_c, class_num_c;
	DevBuf df_px, df_py, df_pxb, df_pyb, df_tx, df_ty, df_bankC, df_bankA, df_eulers, df_SD, df_SW, df_owt, df_dirw;
	DevBuf df_porder;   // fine pixels ordered by 4x4 tiles (for subset_backproject_hash)
	DevBuf df_vmask, df_AAsum, df_XAsum;   // per-class scale-correction pixel masks; per-particle sums
	DevBuf df_bankCm, df_bankAm, df_G, df_H, df_Cw2, df_oclass;   // multi-class dense pass
	bool mc_banks_ok = false;
	bool useMultiClassPass(MlOptimiser *baseMLO)
	{
		const char *env = getenv("RELION_FAST_DENSE_MULTICLASS");
		if (env != NULL && atoi(env) == 0) return false;
		return dense_mode == DENSE_FULL && baseMLO->mymodel.nr_classes > 1;
	}
	// masked copies of the FULL projection bank (scale-correction sums), once per iteration
	void buildMaskedBanks(MlOptimiser *baseMLO)
	{
		mc_banks_ok = false;
		if (!vmask_ok || !useMultiClassPass(baseMLO)) return;
		int nrc = baseMLO->mymodel.nr_classes;
		std::vector<int> oc(nof, 0);
		for (int c = 0; c < nrc; c++)
			for (long o = class_first_c[c] * nor; o < (class_first_c[c] + class_num_c[c]) * nor; o++) oc[o] = c;
		df_oclass.ensure((size_t)nof * sizeof(int));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_oclass.p, oc.data(), (size_t)nof * sizeof(int), cudaMemcpyHostToDevice, stream));
		df_bankCm.fit((size_t)nof * ldkf * sizeof(float));
		df_bankAm.fit((size_t)nof * ldp2f * sizeof(float));
		dim3 g((unsigned)nof, (ldkf + 127)/128);
		FastKernels::mask_banks<<<g, 128, 0, stream>>>(df_bankC.as<float>(), df_bankA.as<float>(), df_oclass.as<int>(),
				df_vmask.as<unsigned char>(), npf, ldkf, ldp2f, nof, df_bankCm.as<float>(), df_bankAm.as<float>());
		FAST_CUDA_CHECK(cudaGetLastError());
		FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
		mc_banks_ok = true;
	}
	bool vmask_ok = false;
	void uploadScaleMask(MlOptimiser *baseMLO)
	{
		vmask_ok = false;
		if (!baseMLO->do_scale_correction) return;
		int nrc = baseMLO->mymodel.nr_classes;
		std::vector<unsigned char> m((size_t)nrc * npf, 0);
		for (int c = 0; c < nrc; c++)
			for (int p = 0; p < npf; p++)
			{
				int ires = f_ires[p];
				if (ires > -1 && DIRECT_A1D_ELEM(baseMLO->mymodel.data_vs_prior_class[c], ires) > 3.)
					m[(size_t)c * npf + p] = 1;
			}
		df_vmask.ensure(m.size());
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_vmask.p, m.data(), m.size(), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
		vmask_ok = true;
	}
	void uploadTileOrder()
	{
		std::vector<int> o(npf);
		for (int i = 0; i < npf; i++) o[i] = i;
		std::stable_sort(o.begin(), o.end(), [&](int a, int b) {
			long ta = (long)((f_pyb[a] + 4096) / 4) * 100000 + f_pxb[a] / 4, tb = (long)((f_pyb[b] + 4096) / 4) * 100000 + f_pxb[b] / 4;
			return ta < tb; });
		df_porder.ensure((size_t)npf * sizeof(int));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_porder.p, o.data(), (size_t)npf * sizeof(int), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
	}
	bool useBpHash()
	{
		const char *env = getenv("RELION_FAST_BP_HASH");
		return !(env != NULL && atoi(env) == 0);
	}
	PinBuf hf_X, hf_Xn, hf_Fs, hf_Fz, hf_a, hf_Q, hf_Cw, hf_Bc, hf_slot;
	DevBuf df_X, df_Xn, df_Fs, df_Fz, df_a, df_Q, df_Cw, df_Bc, df_slot, df_Y, df_Z, df_D, df_Amat, df_Wsum, df_Tsum,
	       df_V, df_AAraw, df_S2, df_AA, df_XA, df_Wtot;
	double t_dense = 0.;
	long n_dense = 0;

	struct DenseResult
	{
		float min_diff2 = 0.f, max_logw = 0.f, max_weight = 0.f, sigw = 0.f;
		double sum_weight = 0.;
		size_t fineIdx = 0;
		float Wtot = 0.f;
		bool cc = false;
		float cc_min_diff2 = 0.f;
		std::vector<float> S2, AA, XA, Tsum;  // AA/XA: nr_classes x npf (subset route); dense route: AAsum/XAsum
		bool has_sums = false;
		double AAsum = 0., XAsum = 0.;
	};

	void readDenseEnv()
	{
		const char *e = getenv("RELION_FAST_DENSE");
		if (e != NULL) dense_enabled = (atoi(e) != 0);
		e = getenv("RELION_FAST_DENSE_MIN_SIG");
		if (e != NULL) dense_threshold = atol(e);
		e = getenv("RELION_FAST_DENSE_GB");
		if (e != NULL) dense_budget_gb = atof(e);
		e = getenv("RELION_FAST_DENSE_AUTO_FRACTION");
		if (e != NULL) { dense_auto_fraction = atof(e); dense_threshold_auto = dense_auto_fraction > 0.; }
		e = getenv("RELION_FAST_SUBSET");
		if (e != NULL) subset_enabled = (atoi(e) != 0);
		e = getenv("RELION_FAST_SUBSET_MAX_MB");
		if (e != NULL) subset_max_bytes = (size_t)(atof(e) * 1024. * 1024.);
		e = getenv("RELION_FAST_SUBSET_SHIFTED_MB");
		if (e != NULL) subset_shifted_max_bytes = (size_t)(atof(e) * 1024. * 1024.);
		e = getenv("RELION_FAST_DENSE_WORK_MB");
		if (e != NULL) dense_work_bytes = std::max((size_t)64 << 20, (size_t)(atof(e) * 1024. * 1024.));
	}

	static bool denseSupported(MlOptimiser *baseMLO)
	{
		if (!baseMLO->do_map) return false;
		if (baseMLO->do_grad || baseMLO->grad_pseudo_halfsets)
		{
			// VDAM: supported for 2D references (2D classification); the bank must be resident (checked in setupDense)
			const char *env = getenv("RELION_FAST_VDAM");
			if (env != NULL && atoi(env) == 0) return false;
			if (baseMLO->mymodel.ref_dim != 2 || baseMLO->is_som_iter || baseMLO->do_som) return false;
		}
		for (int og = 0; og < baseMLO->mydata.numberOfOpticsGroups(); og++)
			if (baseMLO->mydata.obsModel.getCtfPremultiplied(og)) return false;
		return true;
	}

	int dense_verb = 0;

	// Fine projections of orientations [o0, o0+n) (all within class iclass) into bankC/bankA
	void projectFineChunk(int iclass, long o0, long n, float *bankC, float *bankA)
	{
		FastKernels::FastProj pk = makeProj(dense_bundle, iclass, fxdim, fydim);
		FastKernels::make_projection_bank<<<std::min(n, 1L<<20), FAST_BLOCK, 0, stream>>>(
				pk, df_eulers.as<XFLOAT>() + (size_t)o0 * 9, df_px.as<int>(), df_py.as<int>(), npf, ldkf, ldp2f, bankC, bankA, n);
		FAST_CUDA_CHECK(cudaGetLastError());
	}

	// Orientation chunks: (iclass, first fine orientation, count), never crossing class boundaries
	void fineChunks(int nr_classes, std::vector<std::array<long,3> > &chunks)
	{
		chunks.clear();
		for (int iclass = 0; iclass < nr_classes; iclass++)
		{
			if (class_num_c[iclass] == 0) continue;
			long of0 = class_first_c[iclass] * nor, nofc = class_num_c[iclass] * nor;
			for (long o = of0; o < of0 + nofc; o += dense_chunk)
				chunks.push_back({(long)iclass, o, std::min(dense_chunk, of0 + nofc - o)});
		}
	}

	// Per-iteration setup of the dense route: fine pixel set, fine translations/orientations, fine projection
	// bank and the (zeroed) slice banks. Returns whether the dense route can be used this iteration.
	bool setupDense(MlOptimiser *baseMLO, long counter)
	{
		if (counter == dense_counter) return dense_ok;
		dense_counter = counter;
		dense_ok = false;
		dense_used = false;
		if (!denseSupported(baseMLO) || (!dense_enabled && !subset_enabled)) return false;

		auto t0 = std::chrono::steady_clock::now();
		const int optics_group = 0;
		fsize = baseMLO->image_current_size[optics_group];
		fxdim = fsize/2 + 1;
		fydim = fsize;
		AccProjectorKernel pk0 = AccProjectorKernel::makeKernel(dense_bundle->projectors[0], fxdim, fydim, 1, fxdim-1);
		int maxR = pk0.maxR;

		const int *myMresol = baseMLO->Mresol_fine[optics_group].data;
		long nxy = (long)fxdim * fydim;
		if (NZYXSIZE(baseMLO->Mresol_fine[optics_group]) != nxy) return false;
		f_pidx.clear(); f_px.clear(); f_py.clear(); f_pxb.clear(); f_pyb.clear(); f_ires.clear();
		for (long n = 0; n < nxy; n++)
		{
			if (myMresol[n] >= 0 || cc_mode)
			{
				int x = n % fxdim;
				int y = n / fxdim;
				int yp = (y > maxR) ? y - fydim : y;
				int yb = (y > fydim/2) ? y - fydim : y;
				f_pidx.push_back(n); f_px.push_back(x); f_py.push_back(yp); f_pxb.push_back(x); f_pyb.push_back(yb);
				f_ires.push_back(myMresol[n]);
			}
		}
		npf = f_pidx.size();
		ldkf = roundUp(2*npf, 32);
		ldp2f = roundUp(npf, 32);

		// fine translations
		ntr = baseMLO->sampling.oversamplingFactorTranslations(baseMLO->adaptive_oversampling);
		nor = baseMLO->sampling.oversamplingFactorOrientations(baseMLO->adaptive_oversampling);
		ntf = nt * ntr;
		nof = no * nor;
		if (local_mode) nof = 0;
		size_t perOrient = (size_t)(ldkf + ldp2f) * sizeof(float);
		size_t bankBytes = (size_t)nof * perOrient;
		const size_t workBytes = dense_work_bytes;
		size_t budget = (size_t)(dense_budget_gb * 1024. * 1024. * 1024.);
		if (engine_reserve_bytes > 0)
		{
			// What is left of the engine's share of the GPU memory (MlOptimiser::fastGpuReserveBytes) after the buffers
			// it holds now (coarse search, image preparation; all buffers are freed at the end of every iteration),
			// the subset route (two buffers of up to subset_max_bytes) and a margin
			// (the shifted images, at most subset_shifted_max_bytes, are shared with the dense route: in workBytes)
			const size_t other = devBufBytes() + 2 * subset_max_bytes + ((size_t)512 << 20);
			const size_t min_budget = (size_t)4 << 30;
			const size_t left = engine_reserve_bytes > other + min_budget ? engine_reserve_bytes - other : min_budget;
			budget = (getenv("RELION_FAST_DENSE_GB") != NULL) ? std::min(budget, left) : left;
		}
		// deferred slice-bank stash (streaming per batch, see deferDenseParticles): up to 6 GB, at most a quarter of the budget
		const char *e_defer = getenv("RELION_FAST_DENSE_DEFER_GB");
		dd_budget_bytes = (e_defer != NULL) ? (size_t)(atof(e_defer) * 1024. * 1024. * 1024.) : std::min((size_t)6 << 30, budget / 4);
		// The whole bank and the slice bank; with several classes and scale correction also the masked copy of the
		// bank (buildMaskedBanks) and the scale-correction GEMM output (df_G, up to 1.5 GB)
		const char *e_mc = getenv("RELION_FAST_DENSE_MULTICLASS");
		const bool full_masked = baseMLO->mymodel.nr_classes > 1 && baseMLO->do_scale_correction && !(e_mc != NULL && atoi(e_mc) == 0);
		const size_t full_bytes = (full_masked ? 3 : 2) * bankBytes + workBytes + (full_masked ? ((size_t)3 << 29) : 0);
		if (full_bytes <= budget)
		{
			dense_mode = DENSE_FULL;
			dense_chunk = nof;
		}
		else
		{
			dense_chunk = std::max((long)1024, (long)(((size_t)1 << 30) / perOrient));
			dense_chunk = (dense_chunk / 64) * 64;   // keep GEMM sub-matrix pointers 256-byte aligned
			dense_chunk = std::min(dense_chunk, (long)nof);
			if (bankBytes + (size_t)dense_chunk * perOrient + workBytes <= budget)
				dense_mode = DENSE_STREAM_RESIDENT;
			else
				dense_mode = DENSE_STREAM_PERBATCH;
		}
		if ((verb > 0 || dense_verb > 0) && fastVerbose())
		{
			size_t fr = 0, tot = 0;
			cudaMemGetInfo(&fr, &tot);
			std::cout << " Fast refine: dense route mode " << dense_mode << " (fine orientations= " << nof << ", pixels= " << npf
			          << ", bank= " << bankBytes/1e9 << " GB, budget= " << budget/1e9 << " GB, stash= " << dd_budget_bytes/1e9
			          << " GB; engine buffers " << devBufBytes()/1e9 << " GB, GPU free " << fr/1e9 << " GB)" << std::endl;
		}
		RFLOAT my_pixel_size = baseMLO->mydata.getOpticsPixelSize(optics_group);
		int full_size = baseMLO->image_full_size[optics_group];
		f_tx.resize(ntf); f_ty.resize(ntf); f_trans_x.resize(ntf); f_trans_y.resize(ntf);
		std::vector<RFLOAT> ox, oy, oz;
		for (int itrans = 0; itrans < nt; itrans++)
		{
			baseMLO->sampling.getTranslationsInPixel(itrans, baseMLO->adaptive_oversampling, my_pixel_size, ox, oy, oz, false);
			if ((int)ox.size() != ntr) REPORT_ERROR("fast refine: unexpected number of oversampled translations");
			for (int j = 0; j < ntr; j++)
			{
				int t = itrans * ntr + j;
				f_trans_x[t] = ox[j]; f_trans_y[t] = oy[j];
				f_tx[t] = -2 * PI * ox[j] / (double)full_size;
				f_ty[t] = -2 * PI * oy[j] / (double)full_size;
			}
		}

		// fine orientations (same as generateProjectionSetupFine + generateEulerMatrices, no perturbation)
		nr_dir_c = baseMLO->sampling.NrDirections(0, NULL);
		nr_psi_c = baseMLO->sampling.NrPsiSamplings(0, NULL);
		if (local_mode)
		{
			df_px.ensure(npf*sizeof(int)); df_py.ensure(npf*sizeof(int)); df_pxb.ensure(npf*sizeof(int)); df_pyb.ensure(npf*sizeof(int));
			FAST_CUDA_CHECK(cudaMemcpyAsync(df_px.p, f_px.data(), npf*sizeof(int), cudaMemcpyHostToDevice, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(df_py.p, f_py.data(), npf*sizeof(int), cudaMemcpyHostToDevice, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(df_pxb.p, f_pxb.data(), npf*sizeof(int), cudaMemcpyHostToDevice, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(df_pyb.p, f_pyb.data(), npf*sizeof(int), cudaMemcpyHostToDevice, stream));
			uploadTileOrder();
			df_tx.ensure(ntf*sizeof(float)); df_ty.ensure(ntf*sizeof(float));
			FAST_CUDA_CHECK(cudaMemcpyAsync(df_tx.p, f_tx.data(), ntf*sizeof(float), cudaMemcpyHostToDevice, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(df_ty.p, f_ty.data(), ntf*sizeof(float), cudaMemcpyHostToDevice, stream));
			int nrc = baseMLO->mymodel.nr_classes;
			df_dirw.ensure((size_t)nrc * nr_dir_c * sizeof(double));
			FAST_CUDA_CHECK(cudaMemsetAsync(df_dirw.p, 0, (size_t)nrc * nr_dir_c * sizeof(double), stream));
			df_owt.ensure(sizeof(float));
			FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
			dense_ok = true;
			return true;
		}
		ProjectionParams pp;
		std::vector<RFLOAT> rots, tilts, psis, dummy_prior;
		std::vector<int> dummy_ptr;
		for (int oc = 0; oc < no; oc++)
		{
			long ioc = h_ihid[oc];
			long iclass = ioc / (nr_dir_c * nr_psi_c);
			long iorient = ioc - iclass * nr_dir_c * nr_psi_c;
			long idir = iorient / nr_psi_c, ipsi = iorient % nr_psi_c;
			// NOTE: RELION's fine pass (generateProjectionSetupFine) uses HealpixSampling::getOrientations,
			// which includes the random perturbation of this iteration
			baseMLO->sampling.getOrientations(idir, ipsi, baseMLO->adaptive_oversampling, rots, tilts, psis,
					dummy_ptr, dummy_prior, dummy_ptr, dummy_prior);
			if ((int)rots.size() != nor) REPORT_ERROR("fast refine: unexpected number of oversampled orientations");
			for (int j = 0; j < nor; j++)
			{
				pp.rots.push_back(rots[j]); pp.tilts.push_back(tilts[j]); pp.psis.push_back(psis[j]);
			}
		}
		std::vector<XFLOAT> h_eul((size_t)nof * 9);
		Matrix2D<RFLOAT> MBL, MBR;
		generateEulerMatrices(pp, h_eul.data(), true, MBL, MBR);

		// uploads
		df_px.ensure(npf*sizeof(int)); df_py.ensure(npf*sizeof(int)); df_pxb.ensure(npf*sizeof(int)); df_pyb.ensure(npf*sizeof(int));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_px.p, f_px.data(), npf*sizeof(int), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_py.p, f_py.data(), npf*sizeof(int), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_pxb.p, f_pxb.data(), npf*sizeof(int), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_pyb.p, f_pyb.data(), npf*sizeof(int), cudaMemcpyHostToDevice, stream));
		uploadTileOrder();
		uploadScaleMask(baseMLO);
		df_tx.ensure(ntf*sizeof(float)); df_ty.ensure(ntf*sizeof(float));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_tx.p, f_tx.data(), ntf*sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_ty.p, f_ty.data(), ntf*sizeof(float), cudaMemcpyHostToDevice, stream));
		df_eulers.ensure((size_t)nof*9*sizeof(XFLOAT));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_eulers.p, h_eul.data(), (size_t)nof*9*sizeof(XFLOAT), cudaMemcpyHostToDevice, stream));

		dense_halves = baseMLO->grad_pseudo_halfsets ? 2 : 1;
		sgd_bp = baseMLO->do_grad;
		nr_classes_c = baseMLO->mymodel.nr_classes;
		if ((dense_halves > 1 || sgd_bp) && dense_mode != DENSE_FULL)
		{
			dense_ok = false;
			return false;
		}
		long nbank = (dense_mode == DENSE_FULL) ? nof : dense_chunk;
		long nslice = ((dense_mode == DENSE_STREAM_PERBATCH) ? dense_chunk : nof) * dense_halves;
		df_bankC.fit((size_t)nbank * ldkf * sizeof(float));
		df_bankA.fit((size_t)nbank * ldp2f * sizeof(float));
		df_SD.fit((size_t)nslice * ldkf * sizeof(float));
		df_SW.fit((size_t)nslice * ldp2f * sizeof(float));
		df_owt.ensure((size_t)nof * sizeof(float));
		FAST_CUDA_CHECK(cudaMemsetAsync(df_SD.p, 0, (size_t)nslice * ldkf * sizeof(float), stream));
		FAST_CUDA_CHECK(cudaMemsetAsync(df_SW.p, 0, (size_t)nslice * ldp2f * sizeof(float), stream));
		FAST_CUDA_CHECK(cudaMemsetAsync(df_owt.p, 0, (size_t)nof * sizeof(float), stream));
		int nr_classes = baseMLO->mymodel.nr_classes;
		df_dirw.ensure((size_t)nr_classes * nr_dir_c * sizeof(double));
		FAST_CUDA_CHECK(cudaMemsetAsync(df_dirw.p, 0, (size_t)nr_classes * nr_dir_c * sizeof(double), stream));

		if (dense_mode == DENSE_FULL)
			for (int iclass = 0; iclass < nr_classes; iclass++)
			{
				if (class_num_c[iclass] == 0) continue;
				long nofc = class_num_c[iclass] * nor;
				long of0 = class_first_c[iclass] * nor;
				projectFineChunk(iclass, of0, nofc, df_bankC.as<float>() + (size_t)of0 * ldkf, df_bankA.as<float>() + (size_t)of0 * ldp2f);
			}
		buildMaskedBanks(baseMLO);
		FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
		t_bank += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		dense_ok = true;
		return true;
	}

	void ensureDenseBuffers(int nd)
	{
		hf_X.ensure((size_t)nd * 2 * npf * sizeof(float));
		hf_Xn.ensure((size_t)nd * 2 * npf * sizeof(float));
		hf_Fs.ensure((size_t)nd * npf * sizeof(float));
		hf_Fz.ensure((size_t)nd * npf * sizeof(float));
		hf_Cw.ensure((size_t)nd * npf * sizeof(float));
		hf_a.ensure((size_t)nd * ldp2f * sizeof(float));
		hf_Q.ensure((size_t)nd * ldp2f * sizeof(float));
		hf_Bc.ensure((size_t)nd * sizeof(float));
		hf_slot.ensure((size_t)nd * sizeof(int));
	}

	// Pack the fine-pass/store inputs of one dense particle (index id among dense particles; slot = coarse batch slot)
	void packDense(MlOptimiser *baseMLO, FastParticle &fp, int id, int slot)
	{
		OptimisationParamters &op = *fp.op;
		long int part_id = fp.part_id;
		int optics_group = baseMLO->mydata.getOpticsGroup(part_id);
		long int group_id = baseMLO->mydata.getGroupId(part_id);
		RFLOAT scale = baseMLO->do_scale_correction ? baseMLO->mymodel.scale_correction[group_id] : 1.;
		bool ctfcorr = baseMLO->do_ctf_correction && baseMLO->refs_are_ctf_corrected;
		RFLOAT part_scale = 1.;
		if (baseMLO->do_scale_correction)
		{
			part_scale = baseMLO->mymodel.scale_correction[group_id];
			if (part_scale > 10000.)
			{
				CRITICAL(ERRHIGHSCALE);
			}
			else if (part_scale < 0.001)
				part_scale = 0.001;
		}

		MultidimArray<Complex > Fimg, Fimg_nomask;
		windowFourierTransform(op.Fimg[0], Fimg, fsize);
		windowFourierTransform(op.Fimg_nomask[0], Fimg_nomask, fsize);
		if (NZYXSIZE(Fimg) != (size_t)fxdim*fydim || NZYXSIZE(op.local_Minvsigma2) != (size_t)fxdim*fydim ||
		    NZYXSIZE(op.local_Fctf[0]) != (size_t)fxdim*fydim)
			REPORT_ERROR("fast refine: unexpected fine image dimensions");
		RFLOAT Mst0 = 1. / (baseMLO->sigma2_fudge * DIRECT_A1D_ELEM(baseMLO->mymodel.sigma2_noise[optics_group], 0));

		float *X = hf_X.as<float>() + (size_t)id * 2 * npf;
		float *Xn = hf_Xn.as<float>() + (size_t)id * 2 * npf;
		float *Fs = hf_Fs.as<float>() + (size_t)id * npf;
		float *Fz = hf_Fz.as<float>() + (size_t)id * npf;
		float *Cw = hf_Cw.as<float>() + (size_t)id * npf;
		float *a = hf_a.as<float>() + (size_t)id * ldp2f;
		float *Q = hf_Q.as<float>() + (size_t)id * ldp2f;
		double bsum = 0.;
		RFLOAT ccw = cc_mode ? 1. / (op.local_sqrtXi2[0] * op.local_sqrtXi2[0]) : 0.;
		for (int p = 0; p < npf; p++)
		{
			long n = f_pidx[p];
			RFLOAT M = op.local_Minvsigma2.data[n];      // 0 at the origin
			RFLOAT Mst = (n == 0) ? Mst0 : M;            // origin restored for the store
			RFLOAT ctf = op.local_Fctf[0].data[n];
			RFLOAT C = ctfcorr ? ctf : 1.;
			RFLOAT Cst = baseMLO->do_ctf_correction ? ctf * part_scale : part_scale;   // 'ctfs' of storeWeightedSums
			RFLOAT Cwv = baseMLO->refs_are_ctf_corrected ? Cst : part_scale;           // wavg reference factor
			RFLOAT xr = Fimg.data[n].real, xi = Fimg.data[n].imag;
			RFLOAT sxr = xr, sxi = xi;
			if (ctfcorr && fabs(C) <= 1e-8) { sxr *= C; sxi *= C; }
			// scoring image (masked): only the Y-construction uses the |CTF|<=1e-8 replacement
			X[p] = xr; X[npf + p] = xi;
			Xn[p] = Fimg_nomask.data[n].real; Xn[npf + p] = Fimg_nomask.data[n].imag;
			Fs[p] = M * scale * C;
			a[p] = M * scale * scale * C * C / 2.;
			bsum += M * (sxr*sxr + sxi*sxi) / 2.;
			Fz[p] = Cst * Mst;
			Q[p] = Cst * Cst * Mst;
			Cw[p] = Cwv;
			if (ctfcorr && fabs(C) <= 1e-8 && M != 0.)
			{
				// Encode the replaced image for scoring through Fs: Y = M s C T(C X) = (M s C C) T X
				Fs[p] = M * scale * C * C;
			}
			if (cc_mode)
			{
				// CC: numerator weight s C / Xi2, denominator weight s^2 C^2 / Xi2 (all pixels)
				Fs[p] = (ctfcorr && fabs(C) <= 1e-8) ? ccw * scale * C * C : ccw * scale * C;
				a[p] = ccw * scale * scale * C * C;
			}
		}
		for (int p = npf; p < ldp2f; p++) { a[p] = 0.f; Q[p] = 0.f; }
		hf_Bc.as<float>()[id] = bsum + op.highres_Xi2_img[0] / 2.;
		hf_slot.as<int>()[id] = slot;
	}

	// GPU dense fine pass + store for nd packed particles (their coarse masks are in d_mask)
	// ---- Deferred slice-bank accumulation (DENSE_STREAM_PERBATCH): the few broad-posterior particles of all batches
	//      are collected (weights W, Wsum, images Z, Q) and their slice banks are accumulated and backprojected once,
	//      at the end of the iteration (or when the stash is full), instead of once per batch.
	DevBuf dd_W, dd_Ws, dd_Z, dd_Q;
	int dd_n = 0, dd_cap = 0;
	size_t dd_budget_bytes = (size_t)6 << 30;   // set in setupDense
	long dd_ldo = 0, dd_ntf = 0, dd_ldkf = 0, dd_ldp2f = 0;
	bool deferDense()
	{
		const char *env = getenv("RELION_FAST_DENSE_DEFER");
		return !(env != NULL && atoi(env) == 0);
	}
	size_t ddBytesPerParticle() { return ((size_t)nof * ntf + nof + (size_t)ldkf * ntf + ldp2f) * sizeof(float); }
	void flushDeferredDense(int nr_classes)
	{
		if (dd_n == 0) return;
		FAST_CUDA_CHECK(cudaSetDevice(device_id));
		const float one = 1.f, zero = 0.f;
		cublasComputeType_t ct = use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
		std::vector<std::array<long,3> > chunks;
		fineChunks(nr_classes, chunks);
		long ldo = nof;
		df_SD.ensure((size_t)dense_chunk * ldkf * sizeof(float));
		df_SW.ensure((size_t)dense_chunk * ldp2f * sizeof(float));
		for (auto &ch : chunks)
		{
			int iclass = (int)ch[0];
			long o0 = ch[1], m = ch[2];
			FAST_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_T, ldkf, m, dd_n * ntf, &one,
					dd_Z.p, CUDA_R_32F, ldkf, dd_W.as<float>() + o0, CUDA_R_32F, ldo, &zero, df_SD.p, CUDA_R_32F, ldkf, ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
			FAST_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_T, ldp2f, m, dd_n, &one,
					dd_Q.p, CUDA_R_32F, ldp2f, dd_Ws.as<float>() + o0, CUDA_R_32F, ldo, &zero, df_SW.p, CUDA_R_32F, ldp2f, ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
			backprojectSlices(iclass, o0, m, df_SD.as<float>(), df_SW.as<float>());
		}
		FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
		dd_n = 0;
	}
	// Append particles [b0, b0+nb) of the current dense sub-batch to the stash (flushing first if it is full)
	void deferDenseParticles(int nr_classes, int b0, int nb, const float *D, const float *Ws, const float *Z, const float *Q)
	{
		if (dd_cap == 0 || dd_ldo != nof || dd_ntf != ntf || dd_ldkf != ldkf || dd_ldp2f != ldp2f)
		{
			flushDeferredDense(nr_classes);
			dd_cap = std::max(1, (int)((double)dd_budget_bytes / (double)ddBytesPerParticle()));
			dd_cap = std::max(dd_cap, nb);
			dd_W.fit((size_t)dd_cap * nof * ntf * sizeof(float));
			dd_Ws.fit((size_t)dd_cap * nof * sizeof(float));
			dd_Z.fit((size_t)dd_cap * ldkf * ntf * sizeof(float));
			dd_Q.fit((size_t)dd_cap * ldp2f * sizeof(float));
			dd_ldo = nof; dd_ntf = ntf; dd_ldkf = ldkf; dd_ldp2f = ldp2f;
		}
		if (dd_n + nb > dd_cap)
			flushDeferredDense(nr_classes);
		FAST_CUDA_CHECK(cudaMemcpyAsync(dd_W.as<float>() + (size_t)dd_n * ntf * nof, D, (size_t)nb * ntf * nof * sizeof(float), cudaMemcpyDeviceToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(dd_Ws.as<float>() + (size_t)dd_n * nof, Ws, (size_t)nb * nof * sizeof(float), cudaMemcpyDeviceToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(dd_Z.as<float>() + (size_t)dd_n * ntf * ldkf, Z, (size_t)nb * ntf * ldkf * sizeof(float), cudaMemcpyDeviceToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(dd_Q.as<float>() + (size_t)dd_n * ldp2f, Q + (size_t)b0 * ldp2f, (size_t)nb * ldp2f * sizeof(float), cudaMemcpyDeviceToDevice, stream));
		dd_n += nb;
	}

	void densePass(MlOptimiser *baseMLO, int nd, std::vector<DenseResult> &res)
	{
		auto t0 = std::chrono::steady_clock::now();
		FAST_CUDA_CHECK(cudaSetDevice(device_id));
		int nr_classes = baseMLO->mymodel.nr_classes;
		res.resize(nd);
		df_X.ensure((size_t)nd * 2 * npf * sizeof(float)); df_Xn.ensure((size_t)nd * 2 * npf * sizeof(float));
		df_Fs.ensure((size_t)nd * npf * sizeof(float)); df_Fz.ensure((size_t)nd * npf * sizeof(float));
		df_Cw.ensure((size_t)nd * npf * sizeof(float));
		df_a.ensure((size_t)nd * ldp2f * sizeof(float)); df_Q.ensure((size_t)nd * ldp2f * sizeof(float));
		df_Bc.ensure((size_t)nd * sizeof(float)); df_slot.ensure((size_t)nd * sizeof(int));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_X.p, hf_X.p, (size_t)nd * 2 * npf * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_Xn.p, hf_Xn.p, (size_t)nd * 2 * npf * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_Fs.p, hf_Fs.p, (size_t)nd * npf * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_Fz.p, hf_Fz.p, (size_t)nd * npf * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_Cw.p, hf_Cw.p, (size_t)nd * npf * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_a.p, hf_a.p, (size_t)nd * ldp2f * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_Q.p, hf_Q.p, (size_t)nd * ldp2f * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_Bc.p, hf_Bc.p, (size_t)nd * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_slot.p, hf_slot.p, (size_t)nd * sizeof(int), cudaMemcpyHostToDevice, stream));

		size_t maxD = (size_t)1536 << 20;
		int Bs = std::max(1, (int)std::min((size_t)nd, maxD / ((size_t)nof * ntf * sizeof(float))));
		// and the shifted images (df_Y, df_Z, df_V), as in the subset route
		Bs = std::max(1, std::min(Bs, (int)(subset_shifted_max_bytes / std::max((size_t)1, (size_t)3 * ldkf * ntf * sizeof(float)))));
		// and all buffers of a sub-batch within the work memory that the dense budget plans for (dense_work_bytes;
		// DevBuf::ensure allocates 1/8 more): shifted images, D, the class-resolved pixel sums AA and XA (with 100
		// classes in 2D, 1.6 GB each for 1152 particles: out of memory on a shared 46 GB GPU) and, with several
		// classes and scale correction, G, H and Cw2
		{
			const bool mcs = nr_classes > 1 && baseMLO->do_scale_correction;
			const size_t per = ((size_t)3 * ldkf * ntf                  // df_Y, df_Z, df_V
			                    + (size_t)nof * ntf * (mcs ? 2 : 1)       // df_D (and df_G)
			                    + (size_t)2 * nr_classes * npf            // df_AA, df_XA
			                    + (size_t)nof * (mcs ? 3 : 2)             // df_Amat, df_Wsum (and df_H)
			                    + (size_t)ldp2f * (mcs ? 2 : 1) + npf + ntf + 2 * nt + 64) * sizeof(float);
			Bs = std::max(1, std::min(Bs, (int)((dense_work_bytes / 9 * 8) / per)));
		}
		int ldo = nof;
		const float one = 1.f, zero = 0.f;
		cublasComputeType_t ct = use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
		const bool defer = (dense_mode == DENSE_STREAM_PERBATCH) && deferDense();

		for (int b0 = 0; b0 < nd; )
		{
			int nb = std::min(Bs, nd - b0);
			if (dense_half_split > 0 && b0 < dense_half_split) nb = std::min(nb, dense_half_split - b0);   // sub-batches within one half-set
			const int half = (dense_halves > 1 && b0 >= dense_half_split) ? 1 : 0;
			const size_t sd_off = (size_t)half * nof * ldkf, sw_off = (size_t)half * nof * ldp2f;
			df_Y.ensure((size_t)ldkf * nb * ntf * sizeof(float));
			df_Z.ensure((size_t)ldkf * nb * ntf * sizeof(float));
			df_V.ensure((size_t)ldkf * nb * ntf * sizeof(float));
			df_D.ensure((size_t)ldo * nb * ntf * sizeof(float));
			df_Amat.ensure((size_t)ldo * nb * sizeof(float));
			df_Wsum.ensure((size_t)ldo * nb * sizeof(float));
			df_Tsum.ensure((size_t)nb * ntf * sizeof(float));
			df_AAraw.ensure((size_t)ldp2f * nb * sizeof(float));
			df_S2.ensure((size_t)nb * npf * sizeof(float));
			df_AA.ensure((size_t)nr_classes * nb * npf * sizeof(float));
			df_XA.ensure((size_t)nr_classes * nb * npf * sizeof(float));
			df_Wtot.ensure((size_t)nb * sizeof(float));

			{
				int nthreads = std::max(npf, ldkf - 2*npf);
				dim3 grid((nthreads + 127)/128, ntf, nb);
				FastKernels::build_YZ_fine<<<grid, 128, 0, stream>>>(
						df_X.as<float>() + (size_t)b0*2*npf, df_Xn.as<float>() + (size_t)b0*2*npf,
						df_Fs.as<float>() + (size_t)b0*npf, df_Fz.as<float>() + (size_t)b0*npf,
						df_px.as<int>(), df_py.as<int>(), df_pxb.as<int>(), df_pyb.as<int>(),
						df_tx.as<float>(), df_ty.as<float>(), npf, ntf, ldkf, df_Y.as<float>(), df_Z.as<float>());
				FAST_CUDA_CHECK(cudaGetLastError());
			}
			std::vector<std::array<long,3> > chunks;
			fineChunks(nr_classes, chunks);
			if (dense_mode == DENSE_FULL)
			{
				// resident bank: one GEMM over all orientations (chunks only matter for streaming the projections)
				chunks.clear();
				chunks.push_back({-1L, 0L, (long)nof});
			}
			for (auto &ch : chunks)
			{
				long o0 = ch[1], m = ch[2];
				float *bC, *bA;
				if (dense_mode == DENSE_FULL) { bC = df_bankC.as<float>() + (size_t)o0 * ldkf; bA = df_bankA.as<float>() + (size_t)o0 * ldp2f; }
				else { bC = df_bankC.as<float>(); bA = df_bankA.as<float>(); projectFineChunk((int)ch[0], o0, m, bC, bA); }
				FAST_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, m, nb * ntf, ldkf, &one,
						bC, CUDA_R_32F, ldkf, df_Y.p, CUDA_R_32F, ldkf, &zero, df_D.as<float>() + o0, CUDA_R_32F, ldo, ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
				FAST_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, m, nb, ldp2f, &one,
						bA, CUDA_R_32F, ldp2f, df_a.as<float>() + (size_t)b0*ldp2f, CUDA_R_32F, ldp2f, &zero,
						df_Amat.as<float>() + o0, CUDA_R_32F, ldo, ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
			}

			d_minOrd.ensure(nb * sizeof(unsigned int)); d_maxOrd.ensure(nb * sizeof(unsigned int));
			d_sum.ensure(nb * sizeof(double)); d_argmax.ensure(nb * sizeof(unsigned long long));
			FAST_CUDA_CHECK(cudaMemsetAsync(d_minOrd.p, 0xff, nb * sizeof(unsigned int), stream));
			FAST_CUDA_CHECK(cudaMemsetAsync(d_maxOrd.p, 0, nb * sizeof(unsigned int), stream));
			FAST_CUDA_CHECK(cudaMemsetAsync(d_sum.p, 0, nb * sizeof(double), stream));
			FAST_CUDA_CHECK(cudaMemsetAsync(d_argmax.p, 0, nb * sizeof(unsigned long long), stream));
			size_t n = (size_t)nof * ntf;
			int gx = (int)std::min((size_t)128, (n + FAST_BLOCK - 1) / FAST_BLOCK);
			dim3 grid(gx, nb);
			FastKernels::fine_diff2_and_min<<<grid, FAST_BLOCK, 0, stream>>>(df_D.as<float>(), ldo, df_Amat.as<float>(),
					df_Bc.as<float>() + b0, nof, ntf, nor, ntr, nt, d_ihid.as<int>(), d_mask.as<unsigned char>(),
					df_slot.as<int>() + b0, hidden_size, d_minOrd.as<unsigned int>());
			// pdf offsets are those of the coarse batch slots: gather them
			std::vector<float> h_po((size_t)nb * nt);
			std::vector<unsigned char> h_oz((size_t)nb * nt);
			for (int i = 0; i < nb; i++)
			{
				int sl = hf_slot.as<int>()[b0 + i];
				memcpy(&h_po[(size_t)i*nt], h_pdfoff.as<float>() + (size_t)sl*nt, nt*sizeof(float));
				memcpy(&h_oz[(size_t)i*nt], h_offzero.as<unsigned char>() + (size_t)sl*nt, nt);
			}
			DevBuf &dpo = d_pdfoff, &doz = d_offzero;   // coarse buffers are free to reuse now
			dpo.ensure((size_t)nb * nt * sizeof(float)); doz.ensure((size_t)nb * nt);
			FAST_CUDA_CHECK(cudaMemcpyAsync(dpo.p, h_po.data(), (size_t)nb*nt*sizeof(float), cudaMemcpyHostToDevice, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(doz.p, h_oz.data(), (size_t)nb*nt, cudaMemcpyHostToDevice, stream));
			FastKernels::fine_logweights_and_max<<<grid, FAST_BLOCK, 0, stream>>>(df_D.as<float>(), ldo,
					d_logpdf.as<float>(), d_pdfzero.as<unsigned char>(), dpo.as<float>(), doz.as<unsigned char>(),
					d_minOrd.as<unsigned int>(), nof, ntf, nor, ntr, nt, d_maxOrd.as<unsigned int>());
			FastKernels::fine_exp_sum_argmax<<<grid, FAST_BLOCK, 0, stream>>>(df_D.as<float>(), ldo,
					d_maxOrd.as<unsigned int>(), d_ihid.as<int>(), nof, ntf, nor, ntr, nt,
					d_sum.as<double>(), d_argmax.as<unsigned long long>());
			FAST_CUDA_CHECK(cudaGetLastError());

			std::vector<double> h_sum(nb);
			std::vector<unsigned int> h_min(nb), h_max(nb);
			std::vector<unsigned long long> h_arg(nb);
			FAST_CUDA_CHECK(cudaMemcpyAsync(h_sum.data(), d_sum.p, nb*sizeof(double), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(h_min.data(), d_minOrd.p, nb*sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(h_max.data(), d_maxOrd.p, nb*sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(h_arg.data(), d_argmax.p, nb*sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
			std::vector<double> h_thrv(nb);
			for (int i = 0; i < nb; i++)
			{
				if (!(h_sum[i] > 0.))
				{
					CRITICAL(ERRSUMWEIGHTZERO);
				}
				h_thrv[i] = (1. - baseMLO->adaptive_fraction) * h_sum[i];
			}
			d_thr.ensure(nb * sizeof(double));
			FAST_CUDA_CHECK(cudaMemcpyAsync(d_thr.p, h_thrv.data(), nb * sizeof(double), cudaMemcpyHostToDevice, stream));
			// reuse the coarse score buffer pointer for radix select on the fine weights
			d_D.swapWith(df_D);
			radixSelect(nb, ldo, nof, ntf, false, 0);
			d_D.swapWith(df_D);
			std::vector<unsigned int> h_thrbits(nb);
			FAST_CUDA_CHECK(cudaMemcpyAsync(h_thrbits.data(), d_prefix.p, nb*sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));

			FastKernels::normalise_threshold<<<grid, FAST_BLOCK, 0, stream>>>(df_D.as<float>(), ldo, nof, ntf,
					d_prefix.as<unsigned int>(), d_sum.as<double>());
			FastKernels::weight_sums_over_t<<<(nof + 127)/128, 128, 0, stream>>>(df_D.as<float>(), ldo, nof, ntf, nb,
					df_Wsum.as<float>(), df_owt.as<float>());
			FastKernels::weight_sums_over_o<<<nb * ntf, FAST_BLOCK, 0, stream>>>(df_D.as<float>(), ldo, nof, df_Tsum.as<float>());
			FastKernels::accumulate_direction_weights<<<(nof + 127)/128, 128, 0, stream>>>(df_Wsum.as<float>(), ldo, nof, nb, nor,
					d_ihid.as<int>(), (int)nr_psi_c, (int)nr_dir_c, df_dirw.as<double>());
			FAST_CUDA_CHECK(cudaGetLastError());

			// Pass 2 (per class, per orientation chunk): V = bankC W, AAraw = bankA Wsum, slice banks
			//   SD (ldkf x nof) += Z (ldkf x nb*ntf) W^T ; SW (ldp2f x nof) += Q (ldp2f x nb) Wsum^T
			FAST_CUDA_CHECK(cudaMemsetAsync(df_S2.p, 0, (size_t)nb * npf * sizeof(float), stream));
			df_AAsum.ensure((size_t)nb * sizeof(double)); df_XAsum.ensure((size_t)nb * sizeof(double));
			FAST_CUDA_CHECK(cudaMemsetAsync(df_AAsum.p, 0, (size_t)nb * sizeof(double), stream));
			FAST_CUDA_CHECK(cudaMemsetAsync(df_XAsum.p, 0, (size_t)nb * sizeof(double), stream));
			if (useMultiClassPass(baseMLO))
			{
				// All classes at once (resident bank): V = bankC D, AAraw = bankA Wsum, S2 from the totals;
				// scale-correction sums via class-masked banks; slice banks with one GEMM each.
				FAST_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, ldkf, nb * ntf, nof, &one,
						df_bankC.p, CUDA_R_32F, ldkf, df_D.p, CUDA_R_32F, ldo, &zero,
						df_V.p, CUDA_R_32F, ldkf, ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
				FAST_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, ldp2f, nb, nof, &one,
						df_bankA.p, CUDA_R_32F, ldp2f, df_Wsum.p, CUDA_R_32F, ldo, &zero,
						df_AAraw.p, CUDA_R_32F, ldp2f, ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
				FastKernels::weight_sums_over_o<<<nb, FAST_BLOCK, 0, stream>>>(df_Wsum.as<float>(), ldo, nof, df_Wtot.as<float>());
				dim3 g2((npf + 127)/128, nb);
				FastKernels::pixel_stats_acc<<<g2, 128, 0, stream>>>(df_X.as<float>() + (size_t)b0*2*npf, df_Cw.as<float>() + (size_t)b0*npf,
						df_V.as<float>(), df_AAraw.as<float>(), df_Wtot.as<float>(), df_px.as<int>(), df_py.as<int>(),
						df_tx.as<float>(), df_ty.as<float>(), npf, ntf, ldkf, ldp2f, df_S2.as<float>(), NULL, NULL, NULL);
				if (mc_banks_ok)
				{
					// XA(b) = sum_{o,t} W(o,b,t) [bankCm^T U](o,b,t) ; AA(b) = sum_o Wsum(o,b) [bankAm^T Cw^2](o,b)
					int nthreads = std::max(npf, ldkf - 2*npf);
					dim3 gu((nthreads + 127)/128, ntf, nb);
					FastKernels::build_U<<<gu, 128, 0, stream>>>(df_X.as<float>() + (size_t)b0*2*npf, df_Cw.as<float>() + (size_t)b0*npf,
							df_px.as<int>(), df_py.as<int>(), df_tx.as<float>(), df_ty.as<float>(), npf, ntf, ldkf, df_Y.as<float>());
					df_G.ensure((size_t)nof * nb * ntf * sizeof(float));
					FAST_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, nof, nb * ntf, ldkf, &one,
							df_bankCm.p, CUDA_R_32F, ldkf, df_Y.p, CUDA_R_32F, ldkf, &zero,
							df_G.p, CUDA_R_32F, nof, ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
					FastKernels::dot_reduce<<<nb, 256, 0, stream>>>(df_D.as<float>(), ldo, df_G.as<float>(), nof, nof, ntf, df_XAsum.as<double>());
					df_Cw2.ensure((size_t)nb * ldp2f * sizeof(float));
					dim3 gc((ldp2f + 127)/128, nb);
					FastKernels::build_Cw2<<<gc, 128, 0, stream>>>(df_Cw.as<float>() + (size_t)b0*npf, npf, ldp2f, nb, df_Cw2.as<float>());
					df_H.ensure((size_t)nof * nb * sizeof(float));
					FAST_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, nof, nb, ldp2f, &one,
							df_bankAm.p, CUDA_R_32F, ldp2f, df_Cw2.p, CUDA_R_32F, ldp2f, &zero,
							df_H.p, CUDA_R_32F, nof, ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
					FastKernels::dot_reduce<<<nb, 256, 0, stream>>>(df_Wsum.as<float>(), ldo, df_H.as<float>(), nof, nof, 1, df_AAsum.as<double>());
				}
				if (!(dense_mode == DENSE_STREAM_PERBATCH && defer))
				{
					FAST_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_T, ldkf, nof, nb * ntf, &one,
							df_Z.p, CUDA_R_32F, ldkf, df_D.p, CUDA_R_32F, ldo, &one, df_SD.as<float>() + sd_off, CUDA_R_32F, ldkf, ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
					FAST_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_T, ldp2f, nof, nb, &one,
							df_Q.as<float>() + (size_t)b0*ldp2f, CUDA_R_32F, ldp2f, df_Wsum.p, CUDA_R_32F, ldo, &one,
							df_SW.as<float>() + sw_off, CUDA_R_32F, ldp2f, ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
				}
				FAST_CUDA_CHECK(cudaGetLastError());
			}
			else
			{
			fineChunks(nr_classes, chunks);   // per-class chunks (pass 1 may have used a single whole-bank chunk)
			for (int iclass = 0; iclass < nr_classes; iclass++)
			{
				float *AAc = df_AA.as<float>() + (size_t)iclass * nb * npf;
				float *XAc = df_XA.as<float>() + (size_t)iclass * nb * npf;
				if (class_num_c[iclass] == 0)
				{
					FAST_CUDA_CHECK(cudaMemsetAsync(AAc, 0, (size_t)nb * npf * sizeof(float), stream));
					FAST_CUDA_CHECK(cudaMemsetAsync(XAc, 0, (size_t)nb * npf * sizeof(float), stream));
					continue;
				}
				bool first = true;
				for (auto &ch : chunks)
				{
					if (ch[0] != iclass) continue;
					long o0 = ch[1], m = ch[2];
					float *bC, *bA;
					if (dense_mode == DENSE_FULL) { bC = df_bankC.as<float>() + (size_t)o0 * ldkf; bA = df_bankA.as<float>() + (size_t)o0 * ldp2f; }
					else { bC = df_bankC.as<float>(); bA = df_bankA.as<float>(); projectFineChunk(iclass, o0, m, bC, bA); }
					const float *beta = first ? &zero : &one;
					FAST_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, ldkf, nb * ntf, m, &one,
							bC, CUDA_R_32F, ldkf, df_D.as<float>() + o0, CUDA_R_32F, ldo, beta,
							df_V.p, CUDA_R_32F, ldkf, ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
					FAST_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, ldp2f, nb, m, &one,
							bA, CUDA_R_32F, ldp2f, df_Wsum.as<float>() + o0, CUDA_R_32F, ldo, beta,
							df_AAraw.p, CUDA_R_32F, ldp2f, ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
					first = false;
					// slice banks (deferred to the end of the iteration in streaming mode, see deferDenseParticles)
					if (dense_mode == DENSE_STREAM_PERBATCH && defer) continue;
					float *SDp, *SWp;
					const float *sbeta;
					if (dense_mode == DENSE_STREAM_PERBATCH) { SDp = df_SD.as<float>(); SWp = df_SW.as<float>(); sbeta = &zero; }
					else { SDp = df_SD.as<float>() + sd_off + (size_t)o0 * ldkf; SWp = df_SW.as<float>() + sw_off + (size_t)o0 * ldp2f; sbeta = &one; }
					FAST_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_T, ldkf, m, nb * ntf, &one,
							df_Z.p, CUDA_R_32F, ldkf, df_D.as<float>() + o0, CUDA_R_32F, ldo, sbeta, SDp, CUDA_R_32F, ldkf, ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
					FAST_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_T, ldp2f, m, nb, &one,
							df_Q.as<float>() + (size_t)b0*ldp2f, CUDA_R_32F, ldp2f, df_Wsum.as<float>() + o0, CUDA_R_32F, ldo, sbeta,
							SWp, CUDA_R_32F, ldp2f, ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
					if (dense_mode == DENSE_STREAM_PERBATCH)
						backprojectSlices(iclass, o0, m, SDp, SWp);
				}
				FastKernels::weight_sums_over_o<<<nb, FAST_BLOCK, 0, stream>>>(df_Wsum.as<float>() + class_first_c[iclass] * nor, ldo,
						class_num_c[iclass] * nor, df_Wtot.as<float>());
				dim3 g2((npf + 127)/128, nb);
				FastKernels::pixel_stats_acc<<<g2, 128, 0, stream>>>(df_X.as<float>() + (size_t)b0*2*npf, df_Cw.as<float>() + (size_t)b0*npf,
						df_V.as<float>(), df_AAraw.as<float>(), df_Wtot.as<float>(), df_px.as<int>(), df_py.as<int>(),
						df_tx.as<float>(), df_ty.as<float>(), npf, ntf, ldkf, ldp2f, df_S2.as<float>(),
						vmask_ok ? df_vmask.as<unsigned char>() + (size_t)iclass * npf : NULL, df_AAsum.as<double>(), df_XAsum.as<double>());
				FAST_CUDA_CHECK(cudaGetLastError());
			}
			}
			{
				std::vector<float> s2((size_t)nb * npf);
				FAST_CUDA_CHECK(cudaMemcpyAsync(s2.data(), df_S2.p, (size_t)nb * npf * sizeof(float), cudaMemcpyDeviceToHost, stream));
				FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
				for (int i = 0; i < nb; i++)
					res[b0 + i].S2.assign(s2.begin() + (size_t)i*npf, s2.begin() + (size_t)(i+1)*npf);
			}
			if (defer)
				deferDenseParticles(nr_classes, b0, nb, df_D.as<float>(), df_Wsum.as<float>(), df_Z.as<float>(), df_Q.as<float>());
			// Totals over all classes (for sumw_group)
			FastKernels::weight_sums_over_o<<<nb, FAST_BLOCK, 0, stream>>>(df_Wsum.as<float>(), ldo, nof, df_Wtot.as<float>());
			std::vector<double> h_AAs(nb), h_XAs(nb);
			std::vector<float> h_T((size_t)nb * ntf), h_W(nb);
			FAST_CUDA_CHECK(cudaMemcpyAsync(h_AAs.data(), df_AAsum.p, nb*sizeof(double), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(h_XAs.data(), df_XAsum.p, nb*sizeof(double), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(h_T.data(), df_Tsum.p, h_T.size()*sizeof(float), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(h_W.data(), df_Wtot.p, h_W.size()*sizeof(float), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
			for (int i = 0; i < nb; i++)
			{
				DenseResult &R = res[b0 + i];
				R.min_diff2 = FastHost::orderedToFloat(h_min[i]);
				R.max_logw = FastHost::orderedToFloat(h_max[i]);
				R.sum_weight = h_sum[i];
				R.max_weight = FastHost::uintToFloat((unsigned int)(h_arg[i] >> 32));
				R.fineIdx = (size_t)(0xffffffffu - (unsigned int)(h_arg[i] & 0xffffffffull));
				R.sigw = FastHost::uintToFloat(h_thrbits[i]);
				R.Wtot = h_W[i];
				R.AA.clear(); R.XA.clear();
				R.has_sums = true;
				R.AAsum = h_AAs[i]; R.XAsum = h_XAs[i];
				R.Tsum.assign(h_T.begin() + (size_t)i*ntf, h_T.begin() + (size_t)(i+1)*ntf);
			}
			b0 += nb;
		}
		dense_used = true;
		n_dense += nd;
		t_dense += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	}

	// Add the accumulated (class, direction) weights to wsum_model (call under the global lock)
	void flushDirectionWeights(MlOptimiser *baseMLO)
	{
		if (!dense_ok) return;
		int nr_classes = baseMLO->mymodel.nr_classes;
		std::vector<double> h((size_t)nr_classes * nr_dir_c);
		FAST_CUDA_CHECK(cudaMemcpyAsync(h.data(), df_dirw.p, h.size()*sizeof(double), cudaMemcpyDeviceToHost, stream));
		FAST_CUDA_CHECK(cudaMemsetAsync(df_dirw.p, 0, h.size()*sizeof(double), stream));
		FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
		for (int c = 0; c < nr_classes; c++)
		{
			double tot = 0.;
			for (long d = 0; d < nr_dir_c; d++)
			{
				double v = h[(size_t)c*nr_dir_c + d];
				if (v != 0.)
				{
					DIRECT_MULTIDIM_ELEM(baseMLO->wsum_model.pdf_direction[c], d) += v;
					tot += v;
				}
			}
			baseMLO->wsum_model.pdf_class[c] += tot;
		}
	}

	// Backproject slices of fine orientations [o0, o0+n) of class iclass (SD/SW point to the first of these slices)
	// Number of pixel chunks for the backprojection kernels (RELION_FAST_BP_CHUNKS)
	// Splitting each slice's pixels into chunks (grid y) keeps the voxels touched by the blocks in flight within L2:
	// ~768 pixels per chunk measured best (local iterations: subset pass -17%).
	int bpChunks(int npix)
	{
		const char *env = getenv("RELION_FAST_BP_CHUNKS");
		int c = (env != NULL) ? atoi(env) : (npix + 767) / 768;
		return std::max(1, std::min(c, 64));
	}

	void backprojectSlices(int iclass, long o0, long n, const float *SD, const float *SW, int half = 0)
	{
		AccBackprojector &BP = dense_bundle->backprojectors[iclass + half * nr_classes_c];
		FastKernels::FastProj pjs = makeProj(dense_bundle, iclass, fxdim, fydim);
		int nch = bpChunks(npf), pch = (npf + nch - 1) / nch;
		dim3 gbp((unsigned)std::min(n, 1L<<20), nch);
		FastKernels::backproject_slice_bank<<<gbp, FAST_BLOCK, 0, stream>>>(
				SD, ldkf, SW, ldp2f, df_owt.as<float>() + o0, df_eulers.as<XFLOAT>() + (size_t)o0 * 9,
				df_pxb.as<int>(), df_pyb.as<int>(), npf,
				BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight, BP.maxR2, (XFLOAT)BP.padding_factor,
				(unsigned)BP.mdlX, (unsigned)BP.mdlY, BP.mdlInitY, BP.mdlInitZ, n, pch, BP.mdlZ, pjs, sgd_bp ? 1 : 0);
		FAST_CUDA_CHECK(cudaGetLastError());
	}

	// End of the expectation step: backproject the slice bank into RELION's backprojector volumes
	void finaliseDense(MlOptimiser *baseMLO)
	{
		if (!dense_ok || !dense_used) return;
		FAST_CUDA_CHECK(cudaSetDevice(device_id));
		FAST_CUDA_CHECK(cudaDeviceSynchronize());
		if (dense_mode == DENSE_STREAM_PERBATCH)
			flushDeferredDense(baseMLO->mymodel.nr_classes);
		else
		{
			int nr_classes = baseMLO->mymodel.nr_classes;
			for (int half = 0; half < dense_halves; half++)
			for (int iclass = 0; iclass < nr_classes; iclass++)
			{
				if (class_num_c[iclass] == 0) continue;
				long of0 = class_first_c[iclass] * nor, nofc = class_num_c[iclass] * nor;
				backprojectSlices(iclass, of0, nofc, df_SD.as<float>() + (size_t)half * nof * ldkf + (size_t)of0 * ldkf,
						df_SW.as<float>() + (size_t)half * nof * ldp2f + (size_t)of0 * ldp2f, half);
			}
		}
		FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
		dense_used = false;
	}

	// =========================================================================================
	//            Subset route: per-particle lists of fine orientations (peaked posteriors)
	// =========================================================================================
	bool subset_enabled = true;
	// Projections of a particle's significant fine orientations in the subset route are at most this size (bytes):
	// sub-batches stay below it, and particles that alone would need more go to the dense route
	size_t subset_max_bytes = (size_t)768 << 20;
	// Most (particle, fine orientation) entries per call of subsetPass: its per-entry arrays take about 45 bytes each on
	// the GPU (and as much on the host). Larger batches (very broad posteriors, e.g. early iterations of 3D
	// classification) are processed in several calls; the results do not change.
	long subset_max_entries = 12L << 20;
	// The shifted images of a sub-batch (three buffers of pixels x fine translations per particle) are at most this
	// size together (bytes); at full size with many translations, 128 particles needed 7.4 GB (box 320)
	size_t subset_shifted_max_bytes = (size_t)1536 << 20;
	// GPU memory for the buffers of one dense sub-batch (densePass), planned for in the dense budget (setupDense)
	size_t dense_work_bytes = (size_t)3 << 30;
	long dense_all_max_orient = 150000;
	// VDAM (--grad): pseudo half-sets (particles part_id%2 into class volumes iclass + half*K) and residual backprojection
	int dense_halves = 1, dense_half_split = -1, nr_classes_c = 1;
	bool sgd_bp = false;
	double t_subset = 0.;
	long n_subset = 0;
	// several classes: class of each entry; (particle, class) groups; per-class projectors and backprojector arrays;
	// U W^T for the class-masked scale-correction sums, and these sums
	DevBuf ds_eclass, ds_gpart, ds_gcls, ds_gebase, ds_gne, ds_projs, ds_bpptr, ds_Yp, ds_aaxa;
	DevBuf ds_cne, ds_cebase;   // up to mc_small_max classes: per (class, particle) entry ranges (per-class sums)
	int mc_small_max = 8;
	DevBuf ds_count, ds_ocoff, ds_oclist, ds_tcbits, ds_epart, ds_eoc, ds_eior, ds_eorient, ds_eocpos,
	       ds_A, ds_P, ds_Un, ds_D, ds_seg, ds_ne, ds_ebase, ds_Wsum, ds_nsig,
	       ds_elogpdf, ds_epdfzero, ds_eihid, ds_edirid, ds_feul;

	// Entry list for the fine subset pass when it is not derived from the global coarse grid (local searches)
	struct LocalFine
	{
		std::vector<long> ebase;
		std::vector<int> ne;
		std::vector<int> part, orient, ocpos, ior, ihid, dirid;
		std::vector<float> logpdf;
		std::vector<unsigned char> pdfzero;
		std::vector<unsigned int> tcbits;   // per ocpos: nw words
		std::vector<XFLOAT> eulers;         // 9 per orient
	};
	std::vector<int> hs_count, hs_ocoff, hs_oclist;
	std::vector<long> gfirst;   // several classes: first (particle, class) group of each particle (subsetPass)

	static bool subsetSupported(MlOptimiser *baseMLO)
	{
		if (!denseSupported(baseMLO)) return false;
		if (baseMLO->mymodel.nr_classes == 1) return true;
		// Several classes, global searches (RELION_FAST_SUBSET_MULTICLASS=0: dense route or RELION's fine pass, as
		// before): 3D classification, and 2D classification with --maxsig (few significant samples per particle; without
		// it, the dense route takes every particle). Not VDAM.
		const char *e = getenv("RELION_FAST_SUBSET_MULTICLASS");
		if (e != NULL && atoi(e) == 0) return false;
		if (baseMLO->do_grad || baseMLO->grad_pseudo_halfsets || baseMLO->mymodel.orientational_prior_mode != NOPRIOR) return false;
		return baseMLO->mymodel.ref_dim == 3 || (baseMLO->mymodel.ref_dim == 2 && baseMLO->maximum_significants > 0);
	}

	// GPU subset pass for packed particles with ids [id0, id0+ns)
	// Significant coarse orientations of every particle of the batch (from the coarse significance mask)
	DevBuf ds_ident, ds_occ;
	void countSignificantOrientations(int B, std::vector<int> &occ)
	{
		std::vector<int> ident(B);
		for (int i = 0; i < B; i++) ident[i] = i;
		ds_ident.ensure((size_t)B * sizeof(int));
		ds_occ.ensure((size_t)B * sizeof(int));
		FAST_CUDA_CHECK(cudaMemcpyAsync(ds_ident.p, ident.data(), (size_t)B * sizeof(int), cudaMemcpyHostToDevice, stream));
		FastKernels::subset_count<<<B, FAST_BLOCK, 0, stream>>>(d_mask.as<unsigned char>(), hidden_size, ds_ident.as<int>(),
				d_ihid.as<int>(), no, nt, ds_occ.as<int>());
		FAST_CUDA_CHECK(cudaGetLastError());
		occ.resize(B);
		FAST_CUDA_CHECK(cudaMemcpyAsync(occ.data(), ds_occ.p, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost, stream));
		FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
	}

	void subsetPass(MlOptimiser *baseMLO, int id0, int ns, std::vector<DenseResult> &res, LocalFine *lf = NULL)
	{
		auto t0 = std::chrono::steady_clock::now();
		FAST_CUDA_CHECK(cudaSetDevice(device_id));
		res.resize(ns);
		const float one = 1.f, zero = 0.f;
		cublasComputeType_t ct = use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;

		// ---- upload packed inputs
		df_X.ensure((size_t)ns * 2 * npf * sizeof(float)); df_Xn.ensure((size_t)ns * 2 * npf * sizeof(float));
		df_Fs.ensure((size_t)ns * npf * sizeof(float)); df_Fz.ensure((size_t)ns * npf * sizeof(float));
		df_Cw.ensure((size_t)ns * npf * sizeof(float));
		df_a.ensure((size_t)ns * ldp2f * sizeof(float)); df_Q.ensure((size_t)ns * ldp2f * sizeof(float));
		df_Bc.ensure((size_t)ns * sizeof(float)); df_slot.ensure((size_t)ns * sizeof(int));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_X.p, hf_X.as<float>() + (size_t)id0*2*npf, (size_t)ns * 2 * npf * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_Xn.p, hf_Xn.as<float>() + (size_t)id0*2*npf, (size_t)ns * 2 * npf * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_Fs.p, hf_Fs.as<float>() + (size_t)id0*npf, (size_t)ns * npf * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_Fz.p, hf_Fz.as<float>() + (size_t)id0*npf, (size_t)ns * npf * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_Cw.p, hf_Cw.as<float>() + (size_t)id0*npf, (size_t)ns * npf * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_a.p, hf_a.as<float>() + (size_t)id0*ldp2f, (size_t)ns * ldp2f * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_Q.p, hf_Q.as<float>() + (size_t)id0*ldp2f, (size_t)ns * ldp2f * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_Bc.p, hf_Bc.as<float>() + id0, (size_t)ns * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(df_slot.p, hf_slot.as<int>() + id0, (size_t)ns * sizeof(int), cudaMemcpyHostToDevice, stream));
		// translational priors (coarse) of these particles
		{
			std::vector<float> h_po((size_t)ns * nt);
			std::vector<unsigned char> h_oz((size_t)ns * nt);
			for (int i = 0; i < ns; i++)
			{
				int sl = hf_slot.as<int>()[id0 + i];
				memcpy(&h_po[(size_t)i*nt], h_pdfoff.as<float>() + (size_t)sl*nt, nt*sizeof(float));
				memcpy(&h_oz[(size_t)i*nt], h_offzero.as<unsigned char>() + (size_t)sl*nt, nt);
			}
			d_pdfoff.ensure((size_t)ns * nt * sizeof(float)); d_offzero.ensure((size_t)ns * nt);
			FAST_CUDA_CHECK(cudaMemcpyAsync(d_pdfoff.p, h_po.data(), (size_t)ns*nt*sizeof(float), cudaMemcpyHostToDevice, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(d_offzero.p, h_oz.data(), (size_t)ns*nt, cudaMemcpyHostToDevice, stream));
			FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
		}

		int nw = (nt + 31) / 32;
		long ne_total = 0;
		std::vector<int> e_part, e_oc, e_ior, e_orient, e_ocpos, e_ihid, e_dirid, e_class;
		std::vector<float> e_logpdf;
		std::vector<unsigned char> e_pdfzero;
		std::vector<long> ebase(ns);
		std::vector<int> ne(ns);
		const XFLOAT *d_eul_table = df_eulers.as<XFLOAT>();
		if (lf == NULL)
		{
			// ---- per particle significant coarse orientations of the global grid
			ds_count.ensure((size_t)ns * sizeof(int));
			FastKernels::subset_count<<<ns, FAST_BLOCK, 0, stream>>>(d_mask.as<unsigned char>(), hidden_size, df_slot.as<int>(),
					d_ihid.as<int>(), no, nt, ds_count.as<int>());
			hs_count.resize(ns);
			FAST_CUDA_CHECK(cudaMemcpyAsync(hs_count.data(), ds_count.p, ns * sizeof(int), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
			{
				long tot = 0;
				for (int i = 0; i < ns; i++) tot += (long)hs_count[i] * nor;
				if (tot > subset_max_entries && ns > 1)
				{
					// split into groups of particles with at most subset_max_entries entries (at least one particle each)
					const std::vector<int> cnt = hs_count;   // hs_count is reused by the calls below
					std::vector<DenseResult> part;
					int i0 = 0;
					while (i0 < ns)
					{
						int i1 = i0;
						long acc = 0;
						while (i1 < ns && (i1 == i0 || acc + (long)cnt[i1] * nor <= subset_max_entries)) { acc += (long)cnt[i1] * nor; i1++; }
						subsetPass(baseMLO, id0 + i0, i1 - i0, part, NULL);
						for (int i = i0; i < i1; i++) res[i] = std::move(part[i - i0]);
						i0 = i1;
					}
					return;   // the calls above counted their particles and time
				}
			}
			hs_ocoff.resize(ns);
			long total_oc = 0;
			for (int i = 0; i < ns; i++) { hs_ocoff[i] = total_oc; total_oc += hs_count[i]; }
			ds_ocoff.ensure((size_t)ns * sizeof(int));
			ds_oclist.ensure((size_t)std::max(1L, total_oc) * sizeof(int));
			ds_tcbits.ensure((size_t)std::max(1L, total_oc) * nw * sizeof(unsigned int));
			FAST_CUDA_CHECK(cudaMemcpyAsync(ds_ocoff.p, hs_ocoff.data(), ns * sizeof(int), cudaMemcpyHostToDevice, stream));
			FastKernels::subset_fill<<<ns, FAST_BLOCK, 0, stream>>>(d_mask.as<unsigned char>(), hidden_size, df_slot.as<int>(),
					d_ihid.as<int>(), no, nt, nw, ds_ocoff.as<int>(), ds_oclist.as<int>(), ds_tcbits.as<unsigned int>());
			hs_oclist.resize(total_oc);
			FAST_CUDA_CHECK(cudaMemcpyAsync(hs_oclist.data(), ds_oclist.p, total_oc * sizeof(int), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
			ne_total = total_oc * nor;
			e_part.resize(ne_total); e_oc.resize(ne_total); e_ior.resize(ne_total); e_orient.resize(ne_total); e_ocpos.resize(ne_total);
			e_ihid.resize(ne_total); e_dirid.resize(ne_total); e_logpdf.resize(ne_total); e_pdfzero.resize(ne_total);
			e_class.resize(ne_total);
			long e = 0;
			for (int i = 0; i < ns; i++)
			{
				ebase[i] = e;
				ne[i] = hs_count[i] * nor;
				for (int k = 0; k < hs_count[i]; k++)
				{
					int pos = hs_ocoff[i] + k;
					int oc = hs_oclist[pos];
					long ioc = h_ihid[oc];
					long iclass = ioc / (nr_dir_c * nr_psi_c);
					long idir = (ioc - iclass * nr_dir_c * nr_psi_c) / nr_psi_c;
					for (int ior = 0; ior < nor; ior++, e++)
					{
						e_part[e] = i; e_oc[e] = oc; e_ior[e] = ior; e_orient[e] = oc * nor + ior; e_ocpos[e] = pos;
						e_ihid[e] = ioc; e_dirid[e] = iclass * nr_dir_c + idir; e_class[e] = (int)iclass;
						e_logpdf[e] = h_logpdf[oc]; e_pdfzero[e] = h_pdfzero[oc];
					}
				}
			}
		}
		else
		{
			ebase = lf->ebase; ne = lf->ne;
			ne_total = lf->part.size();
			e_part = lf->part; e_ior = lf->ior; e_orient = lf->orient; e_ocpos = lf->ocpos;
			e_ihid = lf->ihid; e_dirid = lf->dirid; e_logpdf = lf->logpdf; e_pdfzero = lf->pdfzero;
			e_oc.assign(ne_total, 0);
			ds_tcbits.ensure(std::max((size_t)1, lf->tcbits.size()) * sizeof(unsigned int));
			FAST_CUDA_CHECK(cudaMemcpyAsync(ds_tcbits.p, lf->tcbits.data(), lf->tcbits.size()*sizeof(unsigned int), cudaMemcpyHostToDevice, stream));
			ds_feul.ensure(std::max((size_t)9, lf->eulers.size()) * sizeof(XFLOAT));
			FAST_CUDA_CHECK(cudaMemcpyAsync(ds_feul.p, lf->eulers.data(), lf->eulers.size()*sizeof(XFLOAT), cudaMemcpyHostToDevice, stream));
			d_eul_table = ds_feul.as<XFLOAT>();
		}
		if (ne_total == 0) return;
		// Several classes (global searches only): each entry is projected with its class's reference and backprojected
		// into its class ((particle, class) groups: a particle's entries are ordered by coarse orientation, i.e. by
		// class); the scale-correction sums use each entry's class mask (subset_masked_sums)
		const int K = (lf == NULL) ? baseMLO->mymodel.nr_classes : 1;
		const bool mc = K > 1;
		std::vector<int> cne;
		std::vector<long> cebase;
		if (mc)
		{
			cne.assign((size_t)K * ns, 0);
			cebase.assign((size_t)K * ns, 0);
			for (int i = 0; i < ns; i++)
			{
				int last = -1;
				for (long e = ebase[i]; e < ebase[i] + ne[i]; e++)
				{
					const int c = e_class[e];
					if (c < last || c >= K) REPORT_ERROR("fast refine: subset entries are not ordered by class");
					if (c != last) { cebase[(size_t)c*ns + i] = e; last = c; }
					cne[(size_t)c*ns + i]++;
				}
				for (int c = 0; c < K; c++)
					if (cne[(size_t)c*ns + i] == 0) cebase[(size_t)c*ns + i] = ebase[i];
			}
			ds_eclass.ensure(ne_total * sizeof(int));
			FAST_CUDA_CHECK(cudaMemcpyAsync(ds_eclass.p, e_class.data(), ne_total*sizeof(int), cudaMemcpyHostToDevice, stream));
			if (K <= mc_small_max)
			{
				ds_cne.ensure((size_t)K * ns * sizeof(int));
				ds_cebase.ensure((size_t)K * ns * sizeof(long));
				FAST_CUDA_CHECK(cudaMemcpyAsync(ds_cne.p, cne.data(), (size_t)K*ns*sizeof(int), cudaMemcpyHostToDevice, stream));
				FAST_CUDA_CHECK(cudaMemcpyAsync(ds_cebase.p, cebase.data(), (size_t)K*ns*sizeof(long), cudaMemcpyHostToDevice, stream));
			}
			// (particle, class) groups in particle order, for the backprojection
			gfirst.assign(ns + 1, 0);
			std::vector<int> gpart, gcls, gne;
			std::vector<long> gebase;
			for (int i = 0; i < ns; i++)
			{
				gfirst[i] = gpart.size();
				for (int c = 0; c < K; c++)
					if (cne[(size_t)c*ns + i] > 0)
					{
						gpart.push_back(i); gcls.push_back(c);
						gebase.push_back(cebase[(size_t)c*ns + i]); gne.push_back(cne[(size_t)c*ns + i]);
					}
			}
			gfirst[ns] = gpart.size();
			const size_t ng = std::max((size_t)1, gpart.size());
			ds_gpart.ensure(ng * sizeof(int)); ds_gcls.ensure(ng * sizeof(int));
			ds_gebase.ensure(ng * sizeof(long)); ds_gne.ensure(ng * sizeof(int));
			FAST_CUDA_CHECK(cudaMemcpyAsync(ds_gpart.p, gpart.data(), gpart.size()*sizeof(int), cudaMemcpyHostToDevice, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(ds_gcls.p, gcls.data(), gcls.size()*sizeof(int), cudaMemcpyHostToDevice, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(ds_gebase.p, gebase.data(), gebase.size()*sizeof(long), cudaMemcpyHostToDevice, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(ds_gne.p, gne.data(), gne.size()*sizeof(int), cudaMemcpyHostToDevice, stream));
			// projector of each class; backprojector arrays of each class
			std::vector<FastKernels::FastProj> projs(K);
			std::vector<XFLOAT*> bpptr((size_t)3 * K, NULL);
			int c_any = 0;
			for (int c = 0; c < K; c++) if (class_num_c[c] > 0) { c_any = c; break; }
			for (int c = 0; c < K; c++)
			{
				projs[c] = makeProj(dense_bundle, class_num_c[c] > 0 ? c : c_any, fxdim, fydim);
				AccBackprojector &BPc = dense_bundle->backprojectors[c];
				bpptr[c] = BPc.d_mdlReal; bpptr[K + c] = BPc.d_mdlImag; bpptr[2*K + c] = BPc.d_mdlWeight;
			}
			ds_projs.ensure((size_t)K * sizeof(FastKernels::FastProj));
			ds_bpptr.ensure(bpptr.size() * sizeof(XFLOAT*));
			FAST_CUDA_CHECK(cudaMemcpyAsync(ds_projs.p, projs.data(), (size_t)K * sizeof(FastKernels::FastProj), cudaMemcpyHostToDevice, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(ds_bpptr.p, bpptr.data(), bpptr.size() * sizeof(XFLOAT*), cudaMemcpyHostToDevice, stream));
			FAST_CUDA_CHECK(cudaStreamSynchronize(stream));   // the host vectors above go out of scope
		}
		ds_epart.ensure(ne_total * sizeof(int)); ds_eoc.ensure(ne_total * sizeof(int)); ds_eior.ensure(ne_total * sizeof(int));
		ds_eorient.ensure(ne_total * sizeof(int)); ds_eocpos.ensure(ne_total * sizeof(int));
		ds_eihid.ensure(ne_total * sizeof(int)); ds_edirid.ensure(ne_total * sizeof(int));
		ds_elogpdf.ensure(ne_total * sizeof(float)); ds_epdfzero.ensure(ne_total);
		ds_A.ensure(ne_total * sizeof(float)); ds_Wsum.ensure(ne_total * sizeof(float)); ds_ebase.ensure(ns * sizeof(long));
		ds_ne.ensure(ns * sizeof(int));
		FAST_CUDA_CHECK(cudaMemcpyAsync(ds_epart.p, e_part.data(), ne_total*sizeof(int), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(ds_eoc.p, e_oc.data(), ne_total*sizeof(int), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(ds_eior.p, e_ior.data(), ne_total*sizeof(int), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(ds_eorient.p, e_orient.data(), ne_total*sizeof(int), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(ds_eocpos.p, e_ocpos.data(), ne_total*sizeof(int), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(ds_eihid.p, e_ihid.data(), ne_total*sizeof(int), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(ds_edirid.p, e_dirid.data(), ne_total*sizeof(int), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(ds_elogpdf.p, e_logpdf.data(), ne_total*sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(ds_epdfzero.p, e_pdfzero.data(), ne_total, cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(ds_ebase.p, ebase.data(), ns*sizeof(long), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(ds_ne.p, ne.data(), ns*sizeof(int), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemsetAsync(ds_A.p, 0, ne_total*sizeof(float), stream));

		FastKernels::FastProj pk = makeProj(dense_bundle, 0, fxdim, fydim);

		// ---- sub-batches bounded by memory
		size_t maxPbytes = subset_max_bytes;
		const size_t shifted_per_particle = (size_t)3 * ldkf * ntf * sizeof(float); // df_Y, df_Z, df_V
		const int nb_max = (int)std::max((size_t)1, std::min((size_t)128, subset_shifted_max_bytes / std::max((size_t)1, shifted_per_particle)));
		int b0 = 0;
		while (b0 < ns)
		{
			int b1 = b0;
			size_t pbytes = 0;
			while (b1 < ns && (b1 - b0) < nb_max)
			{
				size_t add = (size_t)ne[b1] * ldkf * sizeof(float);
				if (b1 > b0 && pbytes + add > maxPbytes) break;
				pbytes += add; b1++;
			}
			int nb = b1 - b0;
			long e0 = ebase[b0];
			long ne_sub = (b1 < ns ? ebase[b1] : ne_total) - e0;
			std::vector<long> seg(nb);
			long dtot = 0;
			for (int i = 0; i < nb; i++) { seg[i] = dtot; dtot += (long)ne[b0+i] * ntf; }

			df_Y.ensure((size_t)ldkf * nb * ntf * sizeof(float));
			df_Z.ensure((size_t)ldkf * nb * ntf * sizeof(float));
			df_V.ensure((size_t)ldkf * nb * ntf * sizeof(float));
			ds_P.ensure((size_t)ne_sub * ldkf * sizeof(float));
			ds_Un.ensure((size_t)ne_sub * ldkf * sizeof(float));
			ds_D.ensure((size_t)dtot * sizeof(float));
			ds_seg.ensure(nb * sizeof(long));
			FAST_CUDA_CHECK(cudaMemcpyAsync(ds_seg.p, seg.data(), nb*sizeof(long), cudaMemcpyHostToDevice, stream));
			df_AAraw.ensure((size_t)ldp2f * nb * sizeof(float));
			// few classes: pixel sums per class ([c][b][p]); otherwise totals and class-masked sums (subset_masked_sums)
			const bool mc_small = mc && K <= mc_small_max;
			const int KS = mc_small ? K : 1;
			df_S2.ensure((size_t)KS * nb * npf * sizeof(float));
			df_AA.ensure((size_t)KS * nb * npf * sizeof(float));
			df_XA.ensure((size_t)KS * nb * npf * sizeof(float));
			df_Wtot.ensure((size_t)KS * nb * sizeof(float));
			df_Tsum.ensure((size_t)nb * ntf * sizeof(float));

			{
				int nthreads = std::max(npf, ldkf - 2*npf);
				dim3 grid((nthreads + 127)/128, ntf, nb);
				FastKernels::build_YZ_fine<<<grid, 128, 0, stream>>>(
						df_X.as<float>() + (size_t)b0*2*npf, df_Xn.as<float>() + (size_t)b0*2*npf,
						df_Fs.as<float>() + (size_t)b0*npf, df_Fz.as<float>() + (size_t)b0*npf,
						df_px.as<int>(), df_py.as<int>(), df_pxb.as<int>(), df_pyb.as<int>(),
						df_tx.as<float>(), df_ty.as<float>(), npf, ntf, ldkf, df_Y.as<float>(), df_Z.as<float>());
			}
			if (!mc)
			{
				FastKernels::subset_project<<<std::min(ne_sub, 1L<<20), FAST_BLOCK, 0, stream>>>(pk, d_eul_table,
						ds_epart.as<int>(), ds_eorient.as<int>(), df_px.as<int>(), df_py.as<int>(),
						df_a.as<float>(), ldp2f, npf, ldkf, e0, ne_sub,
						ds_P.as<float>() - (size_t)e0 * ldkf, ds_A.as<float>());
				FAST_CUDA_CHECK(cudaGetLastError());
			}
			else if (mc_small)
				// few classes: one launch per class (the texture cache then holds one reference at a time)
				for (int c = 0; c < K; c++)
				{
					if (class_num_c[c] == 0) continue;
					FastKernels::FastProj pkc = makeProj(dense_bundle, c, fxdim, fydim);
					FastKernels::subset_project<<<std::min(ne_sub, 1L<<20), FAST_BLOCK, 0, stream>>>(pkc, d_eul_table,
							ds_epart.as<int>(), ds_eorient.as<int>(), df_px.as<int>(), df_py.as<int>(),
							df_a.as<float>(), ldp2f, npf, ldkf, e0, ne_sub,
							ds_P.as<float>() - (size_t)e0 * ldkf, ds_A.as<float>(), ds_eclass.as<int>(), c);
					FAST_CUDA_CHECK(cudaGetLastError());
				}
			else
			{
				// many classes: each entry with the projector of its class
				FastKernels::subset_project_tab<<<std::min(ne_sub, 1L<<20), FAST_BLOCK, 0, stream>>>(pk, d_eul_table,
						ds_epart.as<int>(), ds_eorient.as<int>(), df_px.as<int>(), df_py.as<int>(),
						df_a.as<float>(), ldp2f, npf, ldkf, e0, ne_sub,
						ds_P.as<float>() - (size_t)e0 * ldkf, ds_A.as<float>(), ds_eclass.as<int>(), -1,
						ds_projs.as<FastKernels::FastProj>());
				FAST_CUDA_CHECK(cudaGetLastError());
			}
			// per particle scoring GEMMs: D_b (ne_b x ntf) = P_b^T Y_b
			for (int i = 0; i < nb; i++)
			{
				int b = b0 + i;
				FAST_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, ne[b], ntf, ldkf, &one,
						ds_P.as<float>() + (size_t)(ebase[b] - e0) * ldkf, CUDA_R_32F, ldkf,
						df_Y.as<float>() + (size_t)i * ntf * ldkf, CUDA_R_32F, ldkf, &zero,
						ds_D.as<float>() + seg[i], CUDA_R_32F, ne[b], ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
			}
			d_minOrd.ensure(nb * sizeof(unsigned int)); d_maxOrd.ensure(nb * sizeof(unsigned int));
			d_sum.ensure(nb * sizeof(double)); d_argmax.ensure(nb * sizeof(unsigned long long));
			ds_nsig.ensure(nb * sizeof(unsigned int));
			FAST_CUDA_CHECK(cudaMemsetAsync(d_minOrd.p, 0xff, nb * sizeof(unsigned int), stream));
			FAST_CUDA_CHECK(cudaMemsetAsync(d_maxOrd.p, 0, nb * sizeof(unsigned int), stream));
			FAST_CUDA_CHECK(cudaMemsetAsync(d_sum.p, 0, nb * sizeof(double), stream));
			FAST_CUDA_CHECK(cudaMemsetAsync(d_argmax.p, 0, nb * sizeof(unsigned long long), stream));
			FAST_CUDA_CHECK(cudaMemsetAsync(ds_nsig.p, 0, nb * sizeof(unsigned int), stream));
			long maxn = 0;
			for (int i = 0; i < nb; i++) maxn = std::max(maxn, (long)ne[b0+i] * ntf);
			int gx = (int)std::min(64L, (maxn + FAST_BLOCK - 1) / FAST_BLOCK);
			dim3 grid(gx, nb);
			const long *dseg = ds_seg.as<long>();
			const int *dne = ds_ne.as<int>() + b0;
			const long *debase = ds_ebase.as<long>() + b0;
			std::vector<double> h_sum(nb);
			std::vector<unsigned int> h_min(nb), h_max(nb);
			std::vector<unsigned long long> h_arg(nb);
			std::vector<unsigned int> h_thrbits(nb);
			if (cc_mode)
			{
				FAST_CUDA_CHECK(cudaMemsetAsync(d_argmax.p, 0, nb * sizeof(unsigned long long), stream));
				FastKernels::subset_cc_argmin<<<grid, FAST_BLOCK, 0, stream>>>(ds_D.as<float>(), dseg, dne, debase,
						ds_A.as<float>(), ds_tcbits.as<unsigned int>(), ds_eocpos.as<int>(), nw, ntf, ntr, d_argmax.as<unsigned long long>());
				FastKernels::subset_cc_onehot<<<grid, FAST_BLOCK, 0, stream>>>(ds_D.as<float>(), dseg, dne, debase, ntf,
						d_argmax.as<unsigned long long>(), ds_Wsum.as<float>());
				FAST_CUDA_CHECK(cudaMemcpyAsync(h_arg.data(), d_argmax.p, nb*sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
				FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
				for (int i = 0; i < nb; i++)
				{
					int b = b0 + i;
					long li = (long)(0xffffffffu - (unsigned int)(h_arg[i] & 0xffffffffull));
					int t = li / ne[b];
					int el = li - (long)t * ne[b];
					long e = ebase[b] + el;
					int tc = t / ntr;
					size_t ih = (((size_t)e_ihid[e] * nt + tc) * nor + e_ior[e]) * ntr + (t - tc*ntr);
					unsigned int u = (unsigned int)(h_arg[i] >> 32);   // orderedFloat(-diff2)
					float negd = FastHost::orderedToFloat(u);
					h_min[i] = 0; h_max[i] = 0;
					h_sum[i] = 1.;
					res[b].cc_min_diff2 = -negd;
					res[b].cc = true;
					// encode fine index and unit weight in the same format as the regular path
					h_arg[i] = ((unsigned long long)FastHost::floatBits(1.f) << 32) | (unsigned long long)(0xffffffffu - (unsigned int)ih);
					h_thrbits[i] = FastHost::floatBits(0.999f);
				}
			}
			else
			{
			FastKernels::subset_diff2_min<<<grid, FAST_BLOCK, 0, stream>>>(ds_D.as<float>(), dseg, dne, debase,
					ds_A.as<float>(), df_Bc.as<float>() + b0, ds_tcbits.as<unsigned int>(), ds_eocpos.as<int>(), nw,
					ntf, ntr, d_minOrd.as<unsigned int>());
			FastKernels::subset_logw_max<<<grid, FAST_BLOCK, 0, stream>>>(ds_D.as<float>(), dseg, dne, debase,
					ds_elogpdf.as<float>(), ds_epdfzero.as<unsigned char>(),
					d_pdfoff.as<float>() + (size_t)b0 * nt, d_offzero.as<unsigned char>() + (size_t)b0 * nt, nt,
					d_minOrd.as<unsigned int>(), ntf, ntr, d_maxOrd.as<unsigned int>());
			FastKernels::subset_exp_sum_argmax<<<grid, FAST_BLOCK, 0, stream>>>(ds_D.as<float>(), dseg, dne, debase,
					ds_eihid.as<int>(), ds_eior.as<int>(), d_maxOrd.as<unsigned int>(), ntf, ntr, nt, nor,
					d_sum.as<double>(), d_argmax.as<unsigned long long>());
			FAST_CUDA_CHECK(cudaGetLastError());
			FAST_CUDA_CHECK(cudaMemcpyAsync(h_sum.data(), d_sum.p, nb*sizeof(double), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(h_min.data(), d_minOrd.p, nb*sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(h_max.data(), d_maxOrd.p, nb*sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(h_arg.data(), d_argmax.p, nb*sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
			std::vector<double> h_thrv(nb);
			for (int i = 0; i < nb; i++)
			{
				if (!(h_sum[i] > 0.))
				{
					CRITICAL(ERRSUMWEIGHTZERO);
				}
				h_thrv[i] = (1. - baseMLO->adaptive_fraction) * h_sum[i];
			}
			d_thr.ensure(nb * sizeof(double));
			FAST_CUDA_CHECK(cudaMemcpyAsync(d_thr.p, h_thrv.data(), nb * sizeof(double), cudaMemcpyHostToDevice, stream));
			// segmented radix select
			{
				const int shifts[3] = {20, 10, 0};
				const int nbinsA[3] = {2048, 1024, 1024};
				const unsigned int masks[3] = {0x0u, 0xFFF00000u, 0xFFFFFC00u};
				d_prefix.ensure(nb * sizeof(unsigned int)); d_below.ensure(nb * sizeof(double));
				FAST_CUDA_CHECK(cudaMemsetAsync(d_prefix.p, 0, nb * sizeof(unsigned int), stream));
				FAST_CUDA_CHECK(cudaMemsetAsync(d_below.p, 0, nb * sizeof(double), stream));
				for (int pass = 0; pass < 3; pass++)
				{
					int nbins = nbinsA[pass];
					d_hsum.ensure((size_t)nb * nbins * sizeof(double)); d_hcnt.ensure((size_t)nb * nbins * sizeof(unsigned int));
					FAST_CUDA_CHECK(cudaMemsetAsync(d_hsum.p, 0, (size_t)nb * nbins * sizeof(double), stream));
					FAST_CUDA_CHECK(cudaMemsetAsync(d_hcnt.p, 0, (size_t)nb * nbins * sizeof(unsigned int), stream));
					size_t shm = nbins * (sizeof(double) + sizeof(unsigned int));
					FastKernels::subset_threshold_hist<<<grid, FAST_BLOCK, shm, stream>>>(ds_D.as<float>(), dseg, dne, ntf,
							d_prefix.as<unsigned int>(), masks[pass], shifts[pass], nbins, d_hsum.as<double>(), d_hcnt.as<unsigned int>());
					FastKernels::threshold_select<<<(nb+127)/128, 128, 0, stream>>>(d_hsum.as<double>(), d_hcnt.as<unsigned int>(),
							nbins, shifts[pass], nb, d_prefix.as<unsigned int>(), d_below.as<double>(), d_thr.as<double>());
				}
				FAST_CUDA_CHECK(cudaGetLastError());
			}
			FAST_CUDA_CHECK(cudaMemcpyAsync(h_thrbits.data(), d_prefix.p, nb*sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
			FastKernels::subset_normalise<<<grid, FAST_BLOCK, 0, stream>>>(ds_D.as<float>(), dseg, dne, debase, ntf,
					d_prefix.as<unsigned int>(), d_sum.as<double>(), ds_Wsum.as<float>(), df_Tsum.as<float>(), ds_nsig.as<unsigned int>());
			}
			{
				dim3 gt(ntf, nb);
				FastKernels::subset_tsum<<<gt, FAST_BLOCK, 0, stream>>>(ds_D.as<float>(), dseg, dne, ntf, df_Tsum.as<float>());
			}
			// per particle store GEMMs: V_b = P_b W_b ; Un_b = Z_b W_b^T
			for (int i = 0; i < nb; i++)
			{
				int b = b0 + i;
				const float *Pb = ds_P.as<float>() + (size_t)(ebase[b] - e0) * ldkf;
				const float *Wb = ds_D.as<float>() + seg[i];
				if (!mc_small)
				FAST_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, ldkf, ntf, ne[b], &one,
						Pb, CUDA_R_32F, ldkf, Wb, CUDA_R_32F, ne[b], &zero,
						df_V.as<float>() + (size_t)i * ntf * ldkf, CUDA_R_32F, ldkf, ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
				FAST_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_T, ldkf, ne[b], ntf, &one,
						df_Z.as<float>() + (size_t)i * ntf * ldkf, CUDA_R_32F, ldkf, Wb, CUDA_R_32F, ne[b], &zero,
						ds_Un.as<float>() + (size_t)(ebase[b] - e0) * ldkf, CUDA_R_32F, ldkf, ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
			}
			if (!mc_small)
			{
				dim3 g2((npf + 127)/128, nb);
				FastKernels::subset_aaraw<<<g2, 128, 0, stream>>>(ds_P.as<float>() - (size_t)e0 * ldkf, ldkf, ds_Wsum.as<float>(),
						dne, debase, npf, ldp2f, df_AAraw.as<float>(), df_Wtot.as<float>());
				FastKernels::pixel_stats<<<g2, 128, 0, stream>>>(df_X.as<float>() + (size_t)b0*2*npf, df_Cw.as<float>() + (size_t)b0*npf,
						df_V.as<float>(), df_AAraw.as<float>(), df_Wtot.as<float>(), df_px.as<int>(), df_py.as<int>(),
						df_tx.as<float>(), df_ty.as<float>(), npf, ntf, ldkf, ldp2f, df_S2.as<float>(), df_AA.as<float>(), df_XA.as<float>());
			}
			else
			{
				// per class: V_bc = P_bc W_bc and the pixel sums of class c (outputs [c][b][p]; S2 summed over the classes)
				dim3 g2((npf + 127)/128, nb);
				for (int c = 0; c < K; c++)
				{
					for (int i = 0; i < nb; i++)
					{
						int b = b0 + i;
						const int nc = cne[(size_t)c*ns + b];
						float *Vi = df_V.as<float>() + (size_t)i * ntf * ldkf;
						if (nc == 0)
						{
							FAST_CUDA_CHECK(cudaMemsetAsync(Vi, 0, (size_t)ntf * ldkf * sizeof(float), stream));
							continue;
						}
						const long r0 = cebase[(size_t)c*ns + b] - ebase[b];
						const float *Pbc = ds_P.as<float>() + (size_t)(ebase[b] - e0 + r0) * ldkf;
						const float *Wbc = ds_D.as<float>() + seg[i] + r0;
						FAST_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, ldkf, ntf, nc, &one,
								Pbc, CUDA_R_32F, ldkf, Wbc, CUDA_R_32F, ne[b], &zero,
								Vi, CUDA_R_32F, ldkf, ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
					}
					FastKernels::subset_aaraw<<<g2, 128, 0, stream>>>(ds_P.as<float>() - (size_t)e0 * ldkf, ldkf, ds_Wsum.as<float>(),
							ds_cne.as<int>() + (size_t)c*ns + b0, ds_cebase.as<long>() + (size_t)c*ns + b0, npf, ldp2f,
							df_AAraw.as<float>(), df_Wtot.as<float>() + (size_t)c*nb);
					FastKernels::pixel_stats<<<g2, 128, 0, stream>>>(df_X.as<float>() + (size_t)b0*2*npf, df_Cw.as<float>() + (size_t)b0*npf,
							df_V.as<float>(), df_AAraw.as<float>(), df_Wtot.as<float>() + (size_t)c*nb, df_px.as<int>(), df_py.as<int>(),
							df_tx.as<float>(), df_ty.as<float>(), npf, ntf, ldkf, ldp2f, df_S2.as<float>() + (size_t)c*nb*npf,
							df_AA.as<float>() + (size_t)c*nb*npf, df_XA.as<float>() + (size_t)c*nb*npf);
				}
				FAST_CUDA_CHECK(cudaGetLastError());
			}
			const bool mc_sums = mc && !mc_small && baseMLO->do_scale_correction && vmask_ok;
			if (mc_sums)
			{
				// Several classes: the scale-correction sums over the pixels of each entry's class mask (see subset_masked_sums);
				// U (shifted images times Cw) in df_Y, which the scoring GEMMs no longer need
				int nthreads = std::max(npf, ldkf - 2*npf);
				dim3 gu((nthreads + 127)/128, ntf, nb);
				FastKernels::build_U<<<gu, 128, 0, stream>>>(df_X.as<float>() + (size_t)b0*2*npf, df_Cw.as<float>() + (size_t)b0*npf,
						df_px.as<int>(), df_py.as<int>(), df_tx.as<float>(), df_ty.as<float>(), npf, ntf, ldkf, df_Y.as<float>());
				ds_Yp.ensure((size_t)ne_sub * ldkf * sizeof(float));
				for (int i = 0; i < nb; i++)
				{
					int b = b0 + i;
					const float *Wb = ds_D.as<float>() + seg[i];
					FAST_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_T, ldkf, ne[b], ntf, &one,
							df_Y.as<float>() + (size_t)i * ntf * ldkf, CUDA_R_32F, ldkf, Wb, CUDA_R_32F, ne[b], &zero,
							ds_Yp.as<float>() + (size_t)(ebase[b] - e0) * ldkf, CUDA_R_32F, ldkf, ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
				}
				ds_aaxa.ensure((size_t)2 * nb * sizeof(double));
				FastKernels::subset_masked_sums<<<nb, FAST_BLOCK, 0, stream>>>(ds_P.as<float>() - (size_t)e0 * ldkf, ds_Yp.as<float>(), ldkf,
						ds_Wsum.as<float>(), ds_eclass.as<int>(), df_vmask.as<unsigned char>(), df_Cw.as<float>() + (size_t)b0*npf,
						dne, debase, e0, npf, ds_aaxa.as<double>(), ds_aaxa.as<double>() + nb);
				FAST_CUDA_CHECK(cudaGetLastError());
			}
			{
				// several classes: one launch per class for few classes (L2 holds one class's arrays), else one launch
				// over (particle, class) groups (hash kernel)
				const bool hash = useBpHash();
				const bool per_class = mc && (mc_small || !hash);
				for (int c = 0; c < (per_class ? K : 1); c++)
				{
				if (per_class && class_num_c[c] == 0) continue;
				AccBackprojector &BPc = dense_bundle->backprojectors[per_class ? c : 0];
				const bool grouped = mc && !per_class;
				if (hash)
				{
					const char *eb = getenv("RELION_FAST_BP_HASH_BITS"), *ep = getenv("RELION_FAST_BP_HASH_PIXELS");
					const int tbits = (eb != NULL) ? atoi(eb) : 11;
					const int pg = (ep != NULL) ? std::max(1, atoi(ep)) : 16;
					const size_t smem = (size_t)16 << tbits;
					// grouped: one block row per (particle, class) group, into that class's arrays; per class: entry ranges of
					// class c for every particle
					const long g0 = grouped ? gfirst[b0] : b0;
					const long ngs = grouped ? gfirst[b1] - gfirst[b0] : nb;
					XFLOAT * const *bpp = grouped ? ds_bpptr.as<XFLOAT*>() : NULL;
					const long *bp_ebase = grouped ? ds_gebase.as<long>() : (per_class ? ds_cebase.as<long>() + (size_t)c*ns : ds_ebase.as<long>());
					const int *bp_ne = grouped ? ds_gne.as<int>() : (per_class ? ds_cne.as<int>() + (size_t)c*ns : ds_ne.as<int>());
					dim3 gh((unsigned)std::max(1L, ngs), (unsigned)((npf + pg - 1) / pg));
#define FAST_BP_HASH_LAUNCH2(TB, GR) { static int attr_set = 0; if (!attr_set) { FAST_CUDA_CHECK(cudaFuncSetAttribute(FastKernels::subset_backproject_hash<TB, GR>, \
						cudaFuncAttributeMaxDynamicSharedMemorySize, (int)((size_t)16 << TB))); attr_set = 1; } \
					FastKernels::subset_backproject_hash<TB, GR><<<gh, FAST_BLOCK, smem, stream>>>(ds_Un.as<float>(), ldkf, ds_Wsum.as<float>(), \
						df_Q.as<float>(), ldp2f, ds_eorient.as<int>(), d_eul_table, df_pxb.as<int>(), df_pyb.as<int>(), \
						df_porder.as<int>(), npf, pg, bp_ebase, bp_ne, \
						(int)g0, e0, BPc.d_mdlReal, BPc.d_mdlImag, BPc.d_mdlWeight, BPc.maxR2, (XFLOAT)BPc.padding_factor, \
						(unsigned)BPc.mdlX, (unsigned)BPc.mdlY, BPc.mdlInitY, BPc.mdlInitZ, BPc.mdlZ, \
						grouped ? ds_gpart.as<int>() : NULL, grouped ? ds_gcls.as<int>() : NULL, bpp, grouped ? bpp + K : NULL, grouped ? bpp + 2*K : NULL); }
#define FAST_BP_HASH_LAUNCH(TB) { if (grouped) FAST_BP_HASH_LAUNCH2(TB, true) else FAST_BP_HASH_LAUNCH2(TB, false) }
					if (ngs == 0) {}
					else if (tbits == 11) FAST_BP_HASH_LAUNCH(11)
					else if (tbits == 13) FAST_BP_HASH_LAUNCH(13)
					else FAST_BP_HASH_LAUNCH(12)
#undef FAST_BP_HASH_LAUNCH
#undef FAST_BP_HASH_LAUNCH2
				}
				else
				{
				int nch = bpChunks(npf), pch = (npf + nch - 1) / nch;
				dim3 gbp((unsigned)std::min(ne_sub, 1L<<20), nch);
				FastKernels::subset_backproject<<<gbp, FAST_BLOCK, 0, stream>>>(ds_Un.as<float>(), ldkf, ds_Wsum.as<float>(),
						df_Q.as<float>(), ldp2f, ds_epart.as<int>(), ds_eorient.as<int>(), d_eul_table,
						df_pxb.as<int>(), df_pyb.as<int>(), npf, e0, ne_sub,
						BPc.d_mdlReal, BPc.d_mdlImag, BPc.d_mdlWeight, BPc.maxR2, (XFLOAT)BPc.padding_factor,
						(unsigned)BPc.mdlX, (unsigned)BPc.mdlY, BPc.mdlInitY, BPc.mdlInitZ, pch, BPc.mdlZ,
						mc ? ds_eclass.as<int>() : NULL, mc ? c : -1);
				}
				}
				FastKernels::subset_direction_weights<<<(ne_sub + 255)/256, 256, 0, stream>>>(ds_Wsum.as<float>() + e0,
						ds_edirid.as<int>() + e0, ne_sub, df_dirw.as<double>());
				FAST_CUDA_CHECK(cudaGetLastError());
				if (fastVerbose() && getenv("RELION_FAST_BP_STATS") != NULL)
				{
					std::vector<float> hw(ne_sub);
					FAST_CUDA_CHECK(cudaMemcpyAsync(hw.data(), ds_Wsum.as<float>() + e0, ne_sub*sizeof(float), cudaMemcpyDeviceToHost, stream));
					FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
					long nz = 0; for (long k = 0; k < ne_sub; k++) if (hw[k] != 0.f) nz++;
					bp_stat_entries += ne_sub; bp_stat_nonzero += nz; bp_stat_particles += nb;
				}
			}
			std::vector<float> h_S2((size_t)KS * nb * npf), h_AA((size_t)KS * nb * npf), h_XA((size_t)KS * nb * npf), h_T((size_t)nb * ntf), h_W((size_t)KS * nb);
			std::vector<double> h_aaxa(mc_sums ? 2 * nb : 0);
			if (mc_sums)
				FAST_CUDA_CHECK(cudaMemcpyAsync(h_aaxa.data(), ds_aaxa.p, 2 * nb * sizeof(double), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(h_S2.data(), df_S2.p, h_S2.size()*sizeof(float), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(h_AA.data(), df_AA.p, h_AA.size()*sizeof(float), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(h_XA.data(), df_XA.p, h_XA.size()*sizeof(float), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(h_T.data(), df_Tsum.p, h_T.size()*sizeof(float), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(h_W.data(), df_Wtot.p, h_W.size()*sizeof(float), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
			for (int i = 0; i < nb; i++)
			{
				DenseResult &R = res[b0 + i];
				R.min_diff2 = FastHost::orderedToFloat(h_min[i]);
				R.max_logw = FastHost::orderedToFloat(h_max[i]);
				R.sum_weight = h_sum[i];
				R.max_weight = FastHost::uintToFloat((unsigned int)(h_arg[i] >> 32));
				R.fineIdx = (size_t)(0xffffffffu - (unsigned int)(h_arg[i] & 0xffffffffull));
				R.sigw = FastHost::uintToFloat(h_thrbits[i]);
				if (!mc_small)
				{
					R.Wtot = h_W[i];
					R.S2.assign(h_S2.begin() + (size_t)i*npf, h_S2.begin() + (size_t)(i+1)*npf);
					R.AA.assign(h_AA.begin() + (size_t)i*npf, h_AA.begin() + (size_t)(i+1)*npf);
					R.XA.assign(h_XA.begin() + (size_t)i*npf, h_XA.begin() + (size_t)(i+1)*npf);
				}
				else
				{
					// AA/XA per class ([c*npf + p], masked per class in the epilogue); S2 and Wtot summed over the classes
					R.Wtot = 0.f;
					R.S2.assign(npf, 0.f);
					R.AA.resize((size_t)K * npf);
					R.XA.resize((size_t)K * npf);
					for (int c = 0; c < K; c++)
					{
						const size_t o = ((size_t)c*nb + i) * npf;
						R.Wtot += h_W[(size_t)c*nb + i];
						for (int p = 0; p < npf; p++) R.S2[p] += h_S2[o + p];
						std::copy(h_AA.begin() + o, h_AA.begin() + o + npf, R.AA.begin() + (size_t)c*npf);
						std::copy(h_XA.begin() + o, h_XA.begin() + o + npf, R.XA.begin() + (size_t)c*npf);
					}
				}
				R.has_sums = mc_sums;
				if (mc_sums)
				{
					// several classes: class-masked sums (the per-pixel AA/XA above are not used)
					R.has_sums = true;
					R.AAsum = h_aaxa[i];
					R.XAsum = h_aaxa[nb + i];
				}
				R.Tsum.assign(h_T.begin() + (size_t)i*ntf, h_T.begin() + (size_t)(i+1)*ntf);
			}
			b0 = b1;
		}
		n_subset += ns;
		t_subset += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	}

	// =========================================================================================
	//                         Local angular searches (per-particle priors)
	// =========================================================================================
	struct LocalCoarse
	{
		std::vector<long> ebase;
		std::vector<int> ne;
		std::vector<XFLOAT> rot, tilt, psi;
		std::vector<float> logpdf;
		std::vector<int> ihid, idir, ipsi, dirid;
		std::vector<unsigned int> sigbits;
		std::vector<unsigned int> nsig;
	};
	DevBuf dl_rot, dl_tilt, dl_psi, dl_eul, dl_R, dl_part, dl_orient, dl_ocpos, dl_logpdf, dl_pdfzero, dl_ihid, dl_ior,
	       dl_ones, dl_sigbits, dl_count, dl_ebase, dl_ne, dl_P, dl_D, dl_A, dl_seg;
	double t_localcoarse = 0.;

	void localCoarsePass(MlOptimiser *baseMLO, int B, LocalCoarse &lc)
	{
		auto t0 = std::chrono::steady_clock::now();
		FAST_CUDA_CHECK(cudaSetDevice(device_id));
		const float one = 1.f, zero = 0.f;
		cublasComputeType_t ct = use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
		long ne_total = lc.rot.size();
		int nw = (nt + 31) / 32;
		lc.sigbits.assign((size_t)ne_total * nw, 0u);
		lc.nsig.assign(B, 0u);
		if (ne_total == 0) return;

		// packed coarse particle data
		d_X.ensure((size_t)B * 2 * npix * sizeof(float)); d_F.ensure((size_t)B * npix * sizeof(float));
		d_a.ensure((size_t)B * ldp2 * sizeof(float)); d_Bc.ensure((size_t)B * sizeof(float));
		d_pdfoff.ensure((size_t)B * nt * sizeof(float)); d_offzero.ensure((size_t)B * nt);
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_X.p, h_X.p, (size_t)B * 2 * npix * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_F.p, h_F.p, (size_t)B * npix * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_a.p, h_a.p, (size_t)B * ldp2 * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_Bc.p, h_Bc.p, (size_t)B * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_pdfoff.p, h_pdfoff.p, (size_t)B * nt * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_offzero.p, h_offzero.p, (size_t)B * nt, cudaMemcpyHostToDevice, stream));

		// perturbed Euler matrices (as AccProjectorPlan::setup for the coarse pass)
		std::vector<XFLOAT> hR(9, 0.f);
		int doR = 0;
		if (ABS(baseMLO->sampling.random_perturbation) > 0.)
		{
			RFLOAT myperturb = baseMLO->sampling.random_perturbation * baseMLO->sampling.getAngularSampling();
			Matrix2D<RFLOAT> R(3,3);
			Euler_angles2matrix(myperturb, myperturb, myperturb, R);
			for (int i = 0; i < 9; i++) hR[i] = (XFLOAT) R.mdata[i];
			doR = 1;
		}
		dl_R.ensure(9 * sizeof(XFLOAT));
		dl_rot.ensure(ne_total * sizeof(XFLOAT)); dl_tilt.ensure(ne_total * sizeof(XFLOAT)); dl_psi.ensure(ne_total * sizeof(XFLOAT));
		dl_eul.ensure(ne_total * 9 * sizeof(XFLOAT));
		FAST_CUDA_CHECK(cudaMemcpyAsync(dl_R.p, hR.data(), 9 * sizeof(XFLOAT), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(dl_rot.p, lc.rot.data(), ne_total * sizeof(XFLOAT), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(dl_tilt.p, lc.tilt.data(), ne_total * sizeof(XFLOAT), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(dl_psi.p, lc.psi.data(), ne_total * sizeof(XFLOAT), cudaMemcpyHostToDevice, stream));
		FastKernels::make_eulers_perturbed<<<(ne_total + 127)/128, 128, 0, stream>>>(dl_rot.as<XFLOAT>(), dl_tilt.as<XFLOAT>(),
				dl_psi.as<XFLOAT>(), dl_R.as<XFLOAT>(), doR, ne_total, dl_eul.as<XFLOAT>());

		// entry arrays
		std::vector<int> e_part(ne_total), e_orient(ne_total), e_ior(ne_total, 0);
		for (int b = 0; b < B; b++)
			for (int k = 0; k < lc.ne[b]; k++) e_part[lc.ebase[b] + k] = b;
		for (long e = 0; e < ne_total; e++) e_orient[e] = e;
		std::vector<unsigned char> e_pdfzero(ne_total, 0);
		std::vector<unsigned int> ones((size_t)ne_total * nw, 0xffffffffu);
		dl_part.ensure(ne_total * sizeof(int)); dl_orient.ensure(ne_total * sizeof(int)); dl_ior.ensure(ne_total * sizeof(int));
		dl_logpdf.ensure(ne_total * sizeof(float)); dl_pdfzero.ensure(ne_total); dl_ihid.ensure(ne_total * sizeof(int));
		dl_ones.ensure((size_t)ne_total * nw * sizeof(unsigned int)); dl_sigbits.ensure((size_t)ne_total * nw * sizeof(unsigned int));
		dl_A.ensure(ne_total * sizeof(float)); dl_ebase.ensure(B * sizeof(long)); dl_ne.ensure(B * sizeof(int)); dl_count.ensure(B * sizeof(unsigned int));
		FAST_CUDA_CHECK(cudaMemcpyAsync(dl_part.p, e_part.data(), ne_total * sizeof(int), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(dl_orient.p, e_orient.data(), ne_total * sizeof(int), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(dl_ior.p, e_ior.data(), ne_total * sizeof(int), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(dl_logpdf.p, lc.logpdf.data(), ne_total * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(dl_pdfzero.p, e_pdfzero.data(), ne_total, cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(dl_ihid.p, lc.ihid.data(), ne_total * sizeof(int), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(dl_ones.p, ones.data(), (size_t)ne_total * nw * sizeof(unsigned int), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(dl_ebase.p, lc.ebase.data(), B * sizeof(long), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(dl_ne.p, lc.ne.data(), B * sizeof(int), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemsetAsync(dl_count.p, 0, B * sizeof(unsigned int), stream));

		FastKernels::FastProj pk = makeProj(dense_bundle, 0, cxdim, cydim);
		size_t maxPbytes = (size_t)768 << 20;
		int b0 = 0;
		while (b0 < B)
		{
			int b1 = b0;
			size_t pbytes = 0;
			while (b1 < B && (b1 - b0) < 256)
			{
				size_t add = (size_t)lc.ne[b1] * ldk * sizeof(float);
				if (b1 > b0 && pbytes + add > maxPbytes) break;
				pbytes += add; b1++;
			}
			int nb = b1 - b0;
			long e0 = lc.ebase[b0];
			long ne_sub = (b1 < B ? lc.ebase[b1] : ne_total) - e0;
			std::vector<long> seg(nb);
			long dtot = 0;
			for (int i = 0; i < nb; i++) { seg[i] = dtot; dtot += (long)lc.ne[b0+i] * nt; }
			d_Y.ensure((size_t)ldk * nb * nt * sizeof(float));
			dl_P.ensure((size_t)std::max(1L, ne_sub) * ldk * sizeof(float));
			dl_D.ensure((size_t)std::max(1L, dtot) * sizeof(float));
			dl_seg.ensure(nb * sizeof(long));
			FAST_CUDA_CHECK(cudaMemcpyAsync(dl_seg.p, seg.data(), nb * sizeof(long), cudaMemcpyHostToDevice, stream));
			{
				int nthreads = std::max(npix, ldk - 2*npix);
				dim3 grid((nthreads + 127)/128, nt, nb);
				FastKernels::build_Y<<<grid, 128, 0, stream>>>(d_X.as<float>() + (size_t)b0 * 2 * npix, d_F.as<float>() + (size_t)b0 * npix,
						d_px.as<int>(), d_py.as<int>(), d_tx.as<float>(), d_ty.as<float>(), npix, nt, ldk, d_Y.as<float>());
			}
			if (ne_sub > 0)
				FastKernels::subset_project<<<std::min(ne_sub, 1L<<20), FAST_BLOCK, 0, stream>>>(pk, dl_eul.as<XFLOAT>(),
						dl_part.as<int>(), dl_orient.as<int>(), d_px.as<int>(), d_py.as<int>(), d_a.as<float>(), ldp2, npix, ldk,
						e0, ne_sub, dl_P.as<float>() - (size_t)e0 * ldk, dl_A.as<float>());
			FAST_CUDA_CHECK(cudaGetLastError());
			for (int i = 0; i < nb; i++)
			{
				int b = b0 + i;
				if (lc.ne[b] == 0) continue;
				FAST_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, lc.ne[b], nt, ldk, &one,
						dl_P.as<float>() + (size_t)(lc.ebase[b] - e0) * ldk, CUDA_R_32F, ldk,
						d_Y.as<float>() + (size_t)i * nt * ldk, CUDA_R_32F, ldk, &zero,
						dl_D.as<float>() + seg[i], CUDA_R_32F, lc.ne[b], ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
			}
			d_minOrd.ensure(nb * sizeof(unsigned int)); d_maxOrd.ensure(nb * sizeof(unsigned int));
			d_sum.ensure(nb * sizeof(double)); d_argmax.ensure(nb * sizeof(unsigned long long));
			FAST_CUDA_CHECK(cudaMemsetAsync(d_minOrd.p, 0xff, nb * sizeof(unsigned int), stream));
			FAST_CUDA_CHECK(cudaMemsetAsync(d_maxOrd.p, 0, nb * sizeof(unsigned int), stream));
			FAST_CUDA_CHECK(cudaMemsetAsync(d_sum.p, 0, nb * sizeof(double), stream));
			FAST_CUDA_CHECK(cudaMemsetAsync(d_argmax.p, 0, nb * sizeof(unsigned long long), stream));
			long maxn = 1;
			for (int i = 0; i < nb; i++) maxn = std::max(maxn, (long)lc.ne[b0+i] * nt);
			int gx = (int)std::min(64L, (maxn + FAST_BLOCK - 1) / FAST_BLOCK);
			dim3 grid(gx, nb);
			const long *dseg = dl_seg.as<long>();
			const int *dne = dl_ne.as<int>() + b0;
			const long *debase = dl_ebase.as<long>() + b0;
			FastKernels::subset_diff2_min<<<grid, FAST_BLOCK, 0, stream>>>(dl_D.as<float>(), dseg, dne, debase,
					dl_A.as<float>(), d_Bc.as<float>() + b0, dl_ones.as<unsigned int>(), dl_orient.as<int>(), nw,
					nt, 1, d_minOrd.as<unsigned int>());
			FastKernels::subset_logw_max<<<grid, FAST_BLOCK, 0, stream>>>(dl_D.as<float>(), dseg, dne, debase,
					dl_logpdf.as<float>(), dl_pdfzero.as<unsigned char>(),
					d_pdfoff.as<float>() + (size_t)b0 * nt, d_offzero.as<unsigned char>() + (size_t)b0 * nt, nt,
					d_minOrd.as<unsigned int>(), nt, 1, d_maxOrd.as<unsigned int>());
			FastKernels::subset_exp_sum_argmax<<<grid, FAST_BLOCK, 0, stream>>>(dl_D.as<float>(), dseg, dne, debase,
					dl_ihid.as<int>(), dl_ior.as<int>(), d_maxOrd.as<unsigned int>(), nt, 1, nt, 1,
					d_sum.as<double>(), d_argmax.as<unsigned long long>());
			FAST_CUDA_CHECK(cudaGetLastError());
			std::vector<double> h_sum(nb);
			FAST_CUDA_CHECK(cudaMemcpyAsync(h_sum.data(), d_sum.p, nb*sizeof(double), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
			std::vector<double> h_thrv(nb);
			for (int i = 0; i < nb; i++)
			{
				if (!(h_sum[i] > 0.))
				{
					CRITICAL(ERRFILTEREDZERO);
				}
				h_thrv[i] = (1. - baseMLO->adaptive_fraction) * h_sum[i];
			}
			d_thr.ensure(nb * sizeof(double));
			FAST_CUDA_CHECK(cudaMemcpyAsync(d_thr.p, h_thrv.data(), nb * sizeof(double), cudaMemcpyHostToDevice, stream));
			{
				const int shifts[3] = {20, 10, 0};
				const int nbinsA[3] = {2048, 1024, 1024};
				const unsigned int masks[3] = {0x0u, 0xFFF00000u, 0xFFFFFC00u};
				d_prefix.ensure(nb * sizeof(unsigned int)); d_below.ensure(nb * sizeof(double));
				FAST_CUDA_CHECK(cudaMemsetAsync(d_prefix.p, 0, nb * sizeof(unsigned int), stream));
				FAST_CUDA_CHECK(cudaMemsetAsync(d_below.p, 0, nb * sizeof(double), stream));
				for (int pass = 0; pass < 3; pass++)
				{
					int nbins = nbinsA[pass];
					d_hsum.ensure((size_t)nb * nbins * sizeof(double)); d_hcnt.ensure((size_t)nb * nbins * sizeof(unsigned int));
					FAST_CUDA_CHECK(cudaMemsetAsync(d_hsum.p, 0, (size_t)nb * nbins * sizeof(double), stream));
					FAST_CUDA_CHECK(cudaMemsetAsync(d_hcnt.p, 0, (size_t)nb * nbins * sizeof(unsigned int), stream));
					size_t shm = nbins * (sizeof(double) + sizeof(unsigned int));
					FastKernels::subset_threshold_hist<<<grid, FAST_BLOCK, shm, stream>>>(dl_D.as<float>(), dseg, dne, nt,
							d_prefix.as<unsigned int>(), masks[pass], shifts[pass], nbins, d_hsum.as<double>(), d_hcnt.as<unsigned int>());
					FastKernels::threshold_select<<<(nb+127)/128, 128, 0, stream>>>(d_hsum.as<double>(), d_hcnt.as<unsigned int>(),
							nbins, shifts[pass], nb, d_prefix.as<unsigned int>(), d_below.as<double>(), d_thr.as<double>());
				}
			}
			FastKernels::subset_sigbits<<<grid, FAST_BLOCK, 0, stream>>>(dl_D.as<float>(), dseg, dne, debase, nt, nw,
					d_prefix.as<unsigned int>(), dl_sigbits.as<unsigned int>(), dl_count.as<unsigned int>() + b0);
			FAST_CUDA_CHECK(cudaGetLastError());
			b0 = b1;
		}
		FAST_CUDA_CHECK(cudaMemcpyAsync(lc.sigbits.data(), dl_sigbits.p, (size_t)ne_total * nw * sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(lc.nsig.data(), dl_count.p, B * sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
		FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
		t_localcoarse += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	}

	void ensureBatchBuffers(int B)
	{
		h_X.ensure((size_t)B * 2 * npix * sizeof(float));
		h_F.ensure((size_t)B * npix * sizeof(float));
		h_a.ensure((size_t)B * ldp2 * sizeof(float));
		h_Bc.ensure((size_t)B * sizeof(float));
		h_pdfoff.ensure((size_t)B * nt * sizeof(float));
		h_offzero.ensure((size_t)B * nt);
		h_count.ensure((size_t)B * sizeof(unsigned int));
		h_thr.ensure((size_t)B * sizeof(unsigned int));
	}

	// Phase B: GPU coarse pass for particles [0,B) whose inputs have been packed.
	void coarsePass(MlOptimiser *baseMLO, std::vector<FastParticle> &parts)
	{
		int B = parts.size();
		FAST_CUDA_CHECK(cudaSetDevice(device_id));

		// Upload packed inputs
		d_X.ensure((size_t)B * 2 * npix * sizeof(float));
		d_F.ensure((size_t)B * npix * sizeof(float));
		d_a.ensure((size_t)B * ldp2 * sizeof(float));
		d_Bc.ensure((size_t)B * sizeof(float));
		d_pdfoff.ensure((size_t)B * nt * sizeof(float));
		d_offzero.ensure((size_t)B * nt);
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_X.p, h_X.p, (size_t)B * 2 * npix * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_F.p, h_F.p, (size_t)B * npix * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_a.p, h_a.p, (size_t)B * ldp2 * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_Bc.p, h_Bc.p, (size_t)B * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_pdfoff.p, h_pdfoff.p, (size_t)B * nt * sizeof(float), cudaMemcpyHostToDevice, stream));
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_offzero.p, h_offzero.p, (size_t)B * nt, cudaMemcpyHostToDevice, stream));

		d_mask.ensure((size_t)B * hidden_size);
		FAST_CUDA_CHECK(cudaMemsetAsync(d_mask.p, 0, (size_t)B * hidden_size, stream));
		d_count.ensure((size_t)B * sizeof(unsigned int));
		FAST_CUDA_CHECK(cudaMemsetAsync(d_count.p, 0, (size_t)B * sizeof(unsigned int), stream));

		// Sub-batch so that the score matrix stays below ~1.5 GB
		size_t maxD = (size_t)1536 << 20;
		int Bs = std::max(1, (int)std::min((size_t)B, maxD / ((size_t)no * nt * sizeof(float))));
		int ldo = no;

		for (int b0 = 0; b0 < B; b0 += Bs)
		{
			int nb = std::min(Bs, B - b0);
			d_Y.ensure((size_t)ldk * nb * nt * sizeof(float));
			d_D.ensure((size_t)ldo * nb * nt * sizeof(float));
			d_Amat.ensure((size_t)ldo * nb * sizeof(float));

			// Y
			{
				int nthreads = std::max(npix, ldk - 2*npix);
				dim3 grid((nthreads + 127)/128, nt, nb);
				FastKernels::build_Y<<<grid, 128, 0, stream>>>(
						d_X.as<float>() + (size_t)b0 * 2 * npix,
						d_F.as<float>() + (size_t)b0 * npix,
						d_px.as<int>(), d_py.as<int>(), d_tx.as<float>(), d_ty.as<float>(),
						npix, nt, ldk, d_Y.as<float>());
				FAST_CUDA_CHECK(cudaGetLastError());
			}
			// GEMMs
			const float one = 1.f, zero = 0.f;
			cublasComputeType_t ct = use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
			FAST_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
					no, nb * nt, ldk, &one,
					d_bankC.p, CUDA_R_32F, ldk,
					d_Y.p, CUDA_R_32F, ldk, &zero,
					d_D.p, CUDA_R_32F, ldo, ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
			FAST_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
					no, nb, ldp2, &one,
					d_bankA.p, CUDA_R_32F, ldp2,
					d_a.as<float>() + (size_t)b0 * ldp2, CUDA_R_32F, ldp2, &zero,
					d_Amat.p, CUDA_R_32F, ldo, ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

			if (cc_mode)
			{
				d_argmax.ensure(nb * sizeof(unsigned long long));
				FAST_CUDA_CHECK(cudaMemsetAsync(d_argmax.p, 0, nb * sizeof(unsigned long long), stream));
				size_t n = (size_t)no * nt;
				int gx = (int)std::min((size_t)64, (n + FAST_BLOCK - 1) / FAST_BLOCK);
				dim3 grid(gx, nb);
				FastKernels::cc_coarse_argmin<<<grid, FAST_BLOCK, 0, stream>>>(d_D.as<float>(), ldo, d_Amat.as<float>(),
						d_ihid.as<int>(), no, nt, (float)D2C_BLOCK_SIZE_REF3D, d_argmax.as<unsigned long long>());
				FastKernels::cc_coarse_mask<<<(nb + 127)/128, 128, 0, stream>>>(d_argmax.as<unsigned long long>(), hidden_size, nb,
						d_mask.as<unsigned char>() + (size_t)b0 * hidden_size, d_count.as<unsigned int>() + b0);
				FAST_CUDA_CHECK(cudaGetLastError());
				continue;
			}
			// per-particle reductions
			d_minOrd.ensure(nb * sizeof(unsigned int)); d_maxOrd.ensure(nb * sizeof(unsigned int));
			d_sum.ensure(nb * sizeof(double)); d_argmax.ensure(nb * sizeof(unsigned long long));
			FAST_CUDA_CHECK(cudaMemsetAsync(d_minOrd.p, 0xff, nb * sizeof(unsigned int), stream));
			FAST_CUDA_CHECK(cudaMemsetAsync(d_maxOrd.p, 0, nb * sizeof(unsigned int), stream));
			FAST_CUDA_CHECK(cudaMemsetAsync(d_sum.p, 0, nb * sizeof(double), stream));
			FAST_CUDA_CHECK(cudaMemsetAsync(d_argmax.p, 0, nb * sizeof(unsigned long long), stream));

			size_t n = (size_t)no * nt;
			int gx = (int)std::min((size_t)64, (n + FAST_BLOCK - 1) / FAST_BLOCK);
			dim3 grid(gx, nb);
			FastKernels::diff2_and_min<<<grid, FAST_BLOCK, 0, stream>>>(d_D.as<float>(), ldo, d_Amat.as<float>(),
					d_Bc.as<float>() + b0, no, nt, d_minOrd.as<unsigned int>());
			FastKernels::logweights_and_max<<<grid, FAST_BLOCK, 0, stream>>>(d_D.as<float>(), ldo,
					d_logpdf.as<float>(), d_pdfzero.as<unsigned char>(),
					d_pdfoff.as<float>() + (size_t)b0 * nt, d_offzero.as<unsigned char>() + (size_t)b0 * nt,
					d_minOrd.as<unsigned int>(), no, nt, d_maxOrd.as<unsigned int>());
			FastKernels::exp_sum_argmax<<<grid, FAST_BLOCK, 0, stream>>>(d_D.as<float>(), ldo,
					d_maxOrd.as<unsigned int>(), d_ihid.as<int>(), no, nt,
					d_sum.as<double>(), d_argmax.as<unsigned long long>());
			FAST_CUDA_CHECK(cudaGetLastError());

			// thresholds: thr = (1 - adaptive_fraction) * sum
			std::vector<double> h_sum(nb);
			FAST_CUDA_CHECK(cudaMemcpyAsync(h_sum.data(), d_sum.p, nb * sizeof(double), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
			std::vector<double> h_thrv(nb);
			for (int i = 0; i < nb; i++)
			{
				if (!(h_sum[i] > 0.))
				{
					std::cerr << " fn_img= particle " << parts[b0+i].part_id << " sum of coarse weights is zero" << std::endl;
					CRITICAL(ERRFILTEREDZERO);
				}
				h_thrv[i] = (1. - baseMLO->adaptive_fraction) * h_sum[i];
			}
			d_thr.ensure(nb * sizeof(double));
			FAST_CUDA_CHECK(cudaMemcpyAsync(d_thr.p, h_thrv.data(), nb * sizeof(double), cudaMemcpyHostToDevice, stream));

			radixSelect(nb, ldo, no, nt, false, 0);
			if (baseMLO->maximum_significants > 0)
				radixSelect(nb, ldo, no, nt, true, baseMLO->maximum_significants);

			// final threshold bits -> mask
			FastKernels::significance_mask<<<grid, FAST_BLOCK, 0, stream>>>(d_D.as<float>(), ldo, d_ihid.as<int>(),
					no, nt, d_prefix.as<unsigned int>(), hidden_size,
					d_mask.as<unsigned char>() + (size_t)b0 * hidden_size, d_count.as<unsigned int>() + b0);
			FAST_CUDA_CHECK(cudaGetLastError());
		}

		FAST_CUDA_CHECK(cudaMemcpyAsync(h_count.p, d_count.p, (size_t)B * sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
		FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
	}

	// Copy the coarse significance mask of batch slot i to a RELION Mcoarse_significant array
	void getMask(int i, MultidimArray<bool> &mask)
	{
		mask.resizeNoCp(1,1,1, hidden_size);
		FAST_CUDA_CHECK(cudaMemcpyAsync(mask.data, d_mask.as<unsigned char>() + (size_t)i * hidden_size, hidden_size, cudaMemcpyDeviceToHost, stream));
		FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
	}

	// Exact radix-select of the significance threshold for nb particles in d_D (weights).
	// Result (float bits) in d_prefix. If by_count: maxsig-th largest weight; the final threshold is
	// max(sum-based, count-based) as in RELION.
	void radixSelect(int nb, int ldo, int no_, int nt_, bool by_count, int maxsig)
	{
		const int shifts[3] = {20, 10, 0};
		const int nbinsA[3] = {2048, 1024, 1024};
		const unsigned int masks[3] = {0x0u, 0xFFF00000u, 0xFFFFFC00u};
		DevBuf &pref = by_count ? d_prefix2 : d_prefix;
		pref.ensure(nb * sizeof(unsigned int));
		FAST_CUDA_CHECK(cudaMemsetAsync(pref.p, 0, nb * sizeof(unsigned int), stream));
		if (by_count)
		{
			d_above.ensure(nb * sizeof(unsigned int));
			FAST_CUDA_CHECK(cudaMemsetAsync(d_above.p, 0, nb * sizeof(unsigned int), stream));
		}
		else
		{
			d_below.ensure(nb * sizeof(double));
			FAST_CUDA_CHECK(cudaMemsetAsync(d_below.p, 0, nb * sizeof(double), stream));
		}
		size_t n = (size_t)no_ * nt_;
		int gx = (int)std::min((size_t)64, (n + FAST_BLOCK - 1) / FAST_BLOCK);
		for (int pass = 0; pass < 3; pass++)
		{
			int nbins = nbinsA[pass];
			d_hsum.ensure((size_t)nb * nbins * sizeof(double));
			d_hcnt.ensure((size_t)nb * nbins * sizeof(unsigned int));
			FAST_CUDA_CHECK(cudaMemsetAsync(d_hsum.p, 0, (size_t)nb * nbins * sizeof(double), stream));
			FAST_CUDA_CHECK(cudaMemsetAsync(d_hcnt.p, 0, (size_t)nb * nbins * sizeof(unsigned int), stream));
			dim3 grid(gx, nb);
			size_t shm = nbins * (sizeof(double) + sizeof(unsigned int));
			FastKernels::threshold_hist<<<grid, FAST_BLOCK, shm, stream>>>(d_D.as<float>(), ldo, no_, nt_,
					pref.as<unsigned int>(), masks[pass], shifts[pass], nbins,
					d_hsum.as<double>(), d_hcnt.as<unsigned int>());
			if (by_count)
				FastKernels::threshold_select_count<<<(nb+127)/128, 128, 0, stream>>>(d_hcnt.as<unsigned int>(),
						nbins, shifts[pass], nb, pref.as<unsigned int>(), d_above.as<unsigned int>(), maxsig);
			else
				FastKernels::threshold_select<<<(nb+127)/128, 128, 0, stream>>>(d_hsum.as<double>(), d_hcnt.as<unsigned int>(),
						nbins, shifts[pass], nb, pref.as<unsigned int>(), d_below.as<double>(), d_thr.as<double>());
			FAST_CUDA_CHECK(cudaGetLastError());
		}
		if (by_count)
		{
			// final = max(sum-based, count-based): positive float bits compare like uints
			std::vector<unsigned int> a(nb), b(nb);
			FAST_CUDA_CHECK(cudaMemcpyAsync(a.data(), d_prefix.p, nb*sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaMemcpyAsync(b.data(), d_prefix2.p, nb*sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
			FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
			for (int i = 0; i < nb; i++) a[i] = std::max(a[i], b[i]);
			FAST_CUDA_CHECK(cudaMemcpyAsync(d_prefix.p, a.data(), nb*sizeof(unsigned int), cudaMemcpyHostToDevice, stream));
			FAST_CUDA_CHECK(cudaStreamSynchronize(stream));
		}
	}
};

// --------------------------------------------------------------------------------------------
// Phase A: per particle preparation (replicates the prologue of accDoExpectationOneParticle)
// --------------------------------------------------------------------------------------------
inline void fastPrepareParticleTail(MlOptimiser *baseMLO, FastParticle &fp);

template <class MlClass>
void fastPrepareParticle(MlClass *acc, MlOptimiser *baseMLO, FastParticle &fp, AccPtrFactory ptrFactory)
{
	long int part_id = baseMLO->mydata.sorted_idx[fp.part_id_sorted];
	fp.part_id = part_id;
	SamplingParameters &sp = fp.sp;
	sp.nr_images = baseMLO->mydata.numberOfImagesInParticle(part_id);
	fp.op = new OptimisationParamters(sp.nr_images, part_id, baseMLO->mydata.is_tomo);
	OptimisationParamters &op = *fp.op;

	sp.iclass_min = 0;
	sp.iclass_max = baseMLO->mymodel.nr_classes - 1;

	op.metadata_offset = fp.part_id_sorted - baseMLO->exp_my_first_part_id;

	auto tg0 = std::chrono::steady_clock::now();
	getFourierTransformsAndCtfs<MlClass>(part_id, op, sp, baseMLO, acc, ptrFactory, 0);
	double tg = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
	if (baseMLO->fastEngine)
	{
		#pragma omp atomic
		((Engine*)baseMLO->fastEngine)->t_q_gft_inner += tg;
	}
	fastPrepareParticleTail(baseMLO, fp);
}

// Everything of Phase A that follows getFourierTransformsAndCtfs (coarse sampling parameters + precalculation)
inline void fastPrepareParticleTail(MlOptimiser *baseMLO, FastParticle &fp)
{
	SamplingParameters &sp = fp.sp;
	OptimisationParamters &op = *fp.op;

	sp.itrans_min = 0;
	sp.itrans_max = baseMLO->sampling.NrTranslationalSamplings() - 1;
	sp.idir_min = sp.ipsi_min = 0;
	sp.idir_max = baseMLO->sampling.NrDirections(0, &op.pointer_dir_nonzeroprior) - 1;
	sp.ipsi_max = baseMLO->sampling.NrPsiSamplings(0, &op.pointer_psi_nonzeroprior ) - 1;

	op.significant_weight = -1.;

	// coarse pass sampling parameters
	sp.current_oversampling = 0;
	sp.nr_dir = baseMLO->sampling.NrDirections(0, &op.pointer_dir_nonzeroprior);
	sp.nr_psi = baseMLO->sampling.NrPsiSamplings(0, &op.pointer_psi_nonzeroprior);
	sp.nr_trans = baseMLO->sampling.NrTranslationalSamplings();
	sp.nr_oversampled_rot = baseMLO->sampling.oversamplingFactorOrientations(0);
	sp.nr_oversampled_trans = baseMLO->sampling.oversamplingFactorTranslations(0);
	op.min_diff2 = 0.;

	std::vector<MultidimArray<Complex > > dummy;
	std::vector<std::vector<MultidimArray<Complex > > > dummy2;
	MultidimArray<RFLOAT> dummyRF;
	baseMLO->precalculateShiftedImagesCtfsAndInvSigma2s(false, false, op.part_id, sp.current_oversampling, op.metadata_offset,
			sp.itrans_min, sp.itrans_max, op.Fimg, dummy, op.Fctf, op.old_offset, dummy2, dummy2,
			op.local_Fctf, op.local_sqrtXi2, op.local_Minvsigma2, op.FstMulti, dummyRF);
}

// --------------------------------------------------------------------------------------------
// Phase A, batched: replaces the per-particle getFourierTransformsAndCtfs (dozens of small CUDA calls and
// synchronisations per particle) by a handful of kernels and one batched cuFFT for a chunk of particles.
// Supported: single-image 2D particles, one body, no helices, zero-masked background, no reconstruct images,
// even box size. Produces the same op fields as getFourierTransformsAndCtfs.
// --------------------------------------------------------------------------------------------
inline bool fastBatchedPrepSupported(MlOptimiser *baseMLO)
{
	const char *env = getenv("RELION_FAST_BATCHED_PREP");
	if (env != NULL && atoi(env) == 0) return false;
	if (baseMLO->mydata.is_tomo || baseMLO->mymodel.data_dim != 2) return false;
	if (baseMLO->mymodel.nr_bodies > 1) return false;
	if (baseMLO->do_helical_refine) return false;
	if (baseMLO->mymodel.ref_dim == 2 && baseMLO->helical_tube_outer_diameter > 0.) return false;
	if (!baseMLO->do_zero_mask) return false;
	if (baseMLO->has_converged && baseMLO->do_use_reconstruct_images) return false;
	if (!baseMLO->do_parallel_disc_io) return false;
	if (baseMLO->image_full_size.size() == 0) return false;
	int N = baseMLO->image_full_size[0];
	if (N % 2 != 0) return false;
	for (size_t g = 0; g < baseMLO->image_full_size.size(); g++)
		if (baseMLO->image_full_size[g] != N || baseMLO->image_current_size[g] != baseMLO->image_current_size[0])
			return false;
	return true;
}

// Prologue of getFourierTransformsAndCtfs for the supported case (metadata, priors, rounded old offset)
inline void fastPrepMeta(MlOptimiser *baseMLO, FastParticle &fp, int &dx, int &dy, float &normc, float &radius)
{
	long int part_id = baseMLO->mydata.sorted_idx[fp.part_id_sorted];
	fp.part_id = part_id;
	SamplingParameters &sp = fp.sp;
	sp.nr_images = baseMLO->mydata.numberOfImagesInParticle(part_id);
	if (sp.nr_images != 1)
		REPORT_ERROR("fast refine: batched preparation expects one image per particle");
	fp.op = new OptimisationParamters(sp.nr_images, part_id, baseMLO->mydata.is_tomo);
	OptimisationParamters &op = *fp.op;
	sp.iclass_min = 0;
	sp.iclass_max = baseMLO->mymodel.nr_classes - 1;
	op.metadata_offset = fp.part_id_sorted - baseMLO->exp_my_first_part_id;

	RFLOAT normcorr = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_NORM);
	if (baseMLO->do_split_random_halves)
	{
		int halfset = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_NR_SIGN);
		if (halfset != baseMLO->my_halfset)
		{
			std::cerr << "BUG!!! halfset= " << halfset << " my_halfset= " << baseMLO->my_halfset << " part_id= " << part_id << std::endl;
			REPORT_ERROR("BUG! Mixing gold-standard separation!!!!");
		}
	}
	Matrix1D<RFLOAT> my_old_offset(2), my_prior(2);
	XX(my_old_offset) = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_XOFF);
	YY(my_old_offset) = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_YOFF);
	XX(my_prior)      = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_XOFF_PRIOR);
	YY(my_prior)      = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_YOFF_PRIOR);
	if (XX(my_prior) > 998.99 && XX(my_prior) < 999.01)
		XX(my_prior) = 0.;
	if (YY(my_prior) > 998.99 && YY(my_prior) < 999.01)
		YY(my_prior) = 0.;
	op.prior = my_prior;

	if (baseMLO->mymodel.orientational_prior_mode != NOPRIOR && !(baseMLO->do_skip_align || baseMLO->do_skip_rotate))
	{
		RFLOAT prior_rot = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_ROT_PRIOR);
		RFLOAT prior_tilt = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_TILT_PRIOR);
		RFLOAT prior_psi = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_PSI_PRIOR);
		bool do_auto_refine_local_searches = (baseMLO->do_auto_refine) && (baseMLO->sampling.healpix_order >= baseMLO->autosampling_hporder_local_searches);
		bool do_classification_local_searches = (! baseMLO->do_auto_refine) && (baseMLO->mymodel.orientational_prior_mode == PRIOR_ROTTILT_PSI)
				&& (baseMLO->mymodel.sigma2_rot > 0.) && (baseMLO->mymodel.sigma2_tilt > 0.) && (baseMLO->mymodel.sigma2_psi > 0.);
		bool do_local_angular_searches = (do_auto_refine_local_searches) || (do_classification_local_searches);
		if (prior_rot > 998.99 && prior_rot < 999.01 || (do_local_angular_searches && !baseMLO->keep_angular_priors_fixed))
			prior_rot = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_ROT);
		if (prior_tilt > 998.99 && prior_tilt < 999.01 || (do_local_angular_searches && !baseMLO->keep_angular_priors_fixed))
			prior_tilt = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_TILT);
		if (prior_psi > 998.99 && prior_psi < 999.01 || (do_local_angular_searches && !baseMLO->keep_angular_priors_fixed))
			prior_psi = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_PSI);
		baseMLO->sampling.selectOrientationsWithNonZeroPriorProbabilityFast(prior_rot, prior_tilt, prior_psi,
				sqrt(baseMLO->mymodel.sigma2_rot), sqrt(baseMLO->mymodel.sigma2_tilt), sqrt(baseMLO->mymodel.sigma2_psi),
				op.pointer_dir_nonzeroprior, op.directions_prior, op.pointer_psi_nonzeroprior, op.psi_prior);
		long int nr_orients = baseMLO->sampling.NrDirections(0, &op.pointer_dir_nonzeroprior) * baseMLO->sampling.NrPsiSamplings(0, &op.pointer_psi_nonzeroprior);
		if (nr_orients == 0)
			REPORT_ERROR("Zero orientations fall within the local angular search. Increase the sigma-value(s) on the orientations!");
	}

	my_old_offset.selfROUND();
	op.old_offset = my_old_offset;

	FileName fn_img;
	if (!baseMLO->mydata.getImageNameOnScratch(part_id, fn_img))
	{
		if (op.metadata_offset < baseMLO->fast_fn_imgs.size())
			fn_img = baseMLO->fast_fn_imgs[op.metadata_offset];
		else
		{
			std::istringstream split(baseMLO->exp_fn_img);
			for (int i = 0; i <= op.metadata_offset; i++)
				getline(split, fn_img);
		}
	}
	sp.current_img = fn_img;

	dx = (int) XX(my_old_offset);
	dy = (int) YY(my_old_offset);
	normc = baseMLO->do_norm_correction ? (XFLOAT)(baseMLO->mymodel.avg_norm_correction / normcorr) : 1;
	RFLOAT my_pixel_size = baseMLO->mydata.getImagePixelSize(part_id);
	RFLOAT my_mask_radius = baseMLO->particle_diameter / (2. * my_pixel_size);
	radius = (XFLOAT) my_mask_radius;
	int optics_group = baseMLO->mydata.getOpticsGroup(part_id);
	if (radius < 0)
		radius = ((RFLOAT)baseMLO->image_full_size[optics_group]) / 2.;
}

// Epilogue of getFourierTransformsAndCtfs: host-side arrays from the GPU results, CTF
inline void fastPrepUnpack(MlOptimiser *baseMLO, FastParticle &fp, const float2 *Wn, const float2 *Wm, const float *spec, int N, int C)
{
	OptimisationParamters &op = *fp.op;
	long int part_id = fp.part_id;
	int optics_group = baseMLO->mydata.getOpticsGroup(part_id);
	RFLOAT my_pixel_size = baseMLO->mydata.getImagePixelSize(part_id);
	bool ctf_premultiplied = baseMLO->mydata.obsModel.getCtfPremultiplied(optics_group);
	int oX = C / 2 + 1;

	MultidimArray<Complex > Fimg;
	Fimg.initZeros(1, C, oX);
	for (long n = 0; n < (long)C * oX; n++)
	{
		Fimg.data[n].real = (RFLOAT) Wn[n].x;
		Fimg.data[n].imag = (RFLOAT) Wn[n].y;
	}
	baseMLO->mydata.obsModel.demodulatePhase(optics_group, Fimg);
	baseMLO->mydata.obsModel.divideByMtf(optics_group, Fimg);
	op.Fimg_nomask.at(0) = Fimg;

	for (long n = 0; n < (long)C * oX; n++)
	{
		Fimg.data[n].real = (RFLOAT) Wm[n].x;
		Fimg.data[n].imag = (RFLOAT) Wm[n].y;
	}

	if (baseMLO->image_current_size[optics_group] < baseMLO->image_full_size[optics_group])
	{
		int S = N / 2 + 1;
		op.power_img.at(0).resize(S);
		for (int i = 0; i < S; i++)
			op.power_img.at(0).data[i] = spec[i];
		op.highres_Xi2_img.at(0) = spec[S];
	}
	else
		op.highres_Xi2_img.at(0) = 0.;

	MultidimArray<RFLOAT> Fctf;
	Fctf.resize(Fimg);
	if (baseMLO->do_ctf_correction)
	{
		CTF ctf;
		ctf.setValuesByGroup(
				&(baseMLO->mydata).obsModel, optics_group,
				DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_CTF_DEFOCUS_U),
				DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_CTF_DEFOCUS_V),
				DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_CTF_DEFOCUS_ANGLE),
				DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_CTF_BFACTOR),
				DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_CTF_KFACTOR),
				DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_CTF_PHASE_SHIFT),
				-1.);
		ctf.getFftwImage(Fctf, baseMLO->image_full_size[optics_group], baseMLO->image_full_size[optics_group], my_pixel_size,
				baseMLO->ctf_phase_flipped, baseMLO->only_flip_phases, baseMLO->intact_ctf_first_peak, true, baseMLO->do_ctf_padding);
		if (ctf_premultiplied)
		{
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fctf)
			{
				DIRECT_MULTIDIM_ELEM(Fctf, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
			}
		}
	}
	else
	{
		Fctf.initConstant(1.);
	}
	baseMLO->mydata.obsModel.demodulatePhase(optics_group, Fimg);
	baseMLO->mydata.obsModel.divideByMtf(optics_group, Fimg);
	op.Fimg.at(0) = Fimg;
	op.Fctf.at(0) = Fctf;
}

// Batched Phase A for all particles of the batch. perParticle(i) is called (in OpenMP threads) after each
// particle's op is complete (it performs the remaining per-particle work, e.g. packing).
template <class F>
void fastBatchedPrep(MlOptimiser *baseMLO, Engine *E, std::vector<FastParticle> &parts, RelionError *&err, F perParticle)
{
	int B = parts.size();
	int N = baseMLO->image_full_size[0];
	int C = baseMLO->image_current_size[0];
	int NN = N * N, oX = C / 2 + 1, iX = N / 2 + 1, S = N / 2 + 1;
	const char *envc = getenv("RELION_FAST_PREP_CHUNK");
	int P = (envc != NULL) ? std::max(1, atoi(envc)) : 256;
	P = std::min(P, B);
	float cosine_width = (XFLOAT) baseMLO->width_mask_edge;
	bool do_power = (C < N);

	// buffers
	E->h_praw.ensure((size_t)P * NN * sizeof(float));
	E->d_praw.ensure((size_t)P * NN * sizeof(float));
	E->d_pT.ensure((size_t)P * NN * sizeof(float));
	E->d_pAM.ensure((size_t)2 * P * NN * sizeof(float));
	E->d_pF.ensure((size_t)2 * P * N * iX * sizeof(float2));
	E->d_pW.ensure((size_t)2 * P * C * oX * sizeof(float2));
	E->h_pW.ensure((size_t)2 * P * C * oX * sizeof(float2));
	E->d_pspec.ensure((size_t)P * (S + 1) * sizeof(float));
	E->h_pspec.ensure((size_t)P * (S + 1) * sizeof(float));
	E->d_pparam.ensure((size_t)P * 6 * sizeof(float));
	E->h_pparam.ensure((size_t)P * 6 * sizeof(float));
	if (E->prep_plan == 0 || E->prep_plan_N != N || E->prep_plan_batch != 2 * P)
	{
		if (E->prep_plan != 0) cufftDestroy(E->prep_plan);
		int n[2] = {N, N};
		int inembed[2] = {N, N}, onembed[2] = {N, iX};
		if (cufftPlanMany(&E->prep_plan, 2, n, inembed, 1, NN, onembed, 1, N * iX, CUFFT_R2C, 2 * P) != CUFFT_SUCCESS)
			REPORT_ERROR("fast refine: cuFFT plan creation failed");
		cufftSetStream(E->prep_plan, E->stream);
		E->prep_plan_N = N;
		E->prep_plan_batch = 2 * P;
	}
	float *h_raw = E->h_praw.as<float>();
	float *h_par = E->h_pparam.as<float>();
	int *h_dx = (int*)h_par, *h_dy = (int*)(h_par + P);
	float *h_nc = h_par + 2 * P, *h_rad = h_par + 3 * P, *h_radp = h_par + 4 * P;
	float *d_par = E->d_pparam.as<float>();
	float *d_bg = d_par + 5 * P;
	float *d_raw = E->d_praw.as<float>(), *d_T = E->d_pT.as<float>(), *d_AM = E->d_pAM.as<float>();
	float2 *d_F = E->d_pF.as<float2>(), *d_W = E->d_pW.as<float2>(), *h_W = E->h_pW.as<float2>();
	float *d_spec = E->d_pspec.as<float>(), *h_spec = E->h_pspec.as<float>();
	cudaStream_t st = E->stream;

	for (int c0 = 0; c0 < B; c0 += P)
	{
		int nc = std::min(P, B - c0);
		auto ta = std::chrono::steady_clock::now();
		// metadata + raw images (threads)
		#pragma omp parallel for num_threads(baseMLO->nr_threads) schedule(dynamic,4)
		for (int j = 0; j < nc; j++)
		{
			try
			{
				FastParticle &fp = parts[c0 + j];
				int dx, dy; float ncorr, rad;
				fastPrepMeta(baseMLO, fp, dx, dy, ncorr, rad);
				h_dx[j] = dx; h_dy[j] = dy; h_nc[j] = ncorr; h_rad[j] = rad; h_radp[j] = rad + cosine_width;
				float *dst = h_raw + (size_t)j * NN;
				if (baseMLO->do_preread_images)
				{
					const MultidimArray<float> &im = baseMLO->mydata.particles[fp.part_id].img;
					if (NZYXSIZE(im) != (size_t)NN) REPORT_ERROR("fast refine: unexpected image size");
					for (long n = 0; n < NN; n++) dst[n] = (XFLOAT)(RFLOAT) im.data[n];
				}
				else
				{
					MultidimArray<RFLOAT> &im = baseMLO->exp_imgs[fp.op->metadata_offset];
					if (NZYXSIZE(im) != (size_t)NN) REPORT_ERROR("fast refine: unexpected image size");
					for (long n = 0; n < NN; n++) dst[n] = (XFLOAT) im.data[n];
					im.clear();   // not needed any more (keeps host memory per batch down)
				}
			}
			catch (RelionError XE)
			{
				#pragma omp critical(fast_err)
				if (err == NULL) err = new RelionError(XE.msg, XE.file, XE.line);
			}
		}
		if (err != NULL) return;
		auto tb = std::chrono::steady_clock::now();

		// GPU
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_raw, h_raw, (size_t)nc * NN * sizeof(float), cudaMemcpyHostToDevice, st));
		FAST_CUDA_CHECK(cudaMemcpyAsync(d_par, h_par, (size_t)5 * P * sizeof(float), cudaMemcpyHostToDevice, st));
		FAST_CUDA_CHECK(cudaMemsetAsync(d_T, 0, (size_t)nc * NN * sizeof(float), st));
		dim3 gp((NN + 255) / 256, nc);
		FastKernels::prep_translate<<<gp, 256, 0, st>>>(d_raw, d_T, N, (int*)d_par, (int*)(d_par + P), d_par + 2 * P);
		FastKernels::prep_mask_bg<256><<<nc, 256, 0, st>>>(d_T, N, d_par + 3 * P, d_par + 4 * P, cosine_width, d_bg);
		// A (unmasked) for particles [0,P), M (masked) for [P,2P)
		FastKernels::prep_mask_center<<<gp, 256, 0, st>>>(d_T, d_AM, d_AM + (size_t)P * NN, N,
				d_par + 3 * P, d_par + 4 * P, cosine_width, d_bg);
		FAST_CUDA_CHECK(cudaGetLastError());
		if (cufftExecR2C(E->prep_plan, (cufftReal*)d_AM, (cufftComplex*)d_F) != CUFFT_SUCCESS)
			REPORT_ERROR("fast refine: cuFFT execution failed");
		float scale = (XFLOAT)1 / ((XFLOAT)(NN));
		dim3 gw((C * oX + 255) / 256, nc);
		FastKernels::prep_window<<<gw, 256, 0, st>>>(d_F, d_W, N, C, scale);
		FastKernels::prep_window<<<gw, 256, 0, st>>>(d_F + (size_t)P * N * iX, d_W + (size_t)P * C * oX, N, C, scale);
		if (do_power)
		{
			FAST_CUDA_CHECK(cudaMemsetAsync(d_spec, 0, (size_t)nc * (S + 1) * sizeof(float), st));
			dim3 gpw((N * iX + 127) / 128, nc);
			FastKernels::prep_power<128><<<gpw, 128, 0, st>>>(d_F + (size_t)P * N * iX, N, scale, S, C / 2 + 1, d_spec);
			FAST_CUDA_CHECK(cudaMemcpyAsync(h_spec, d_spec, (size_t)nc * (S + 1) * sizeof(float), cudaMemcpyDeviceToHost, st));
		}
		FAST_CUDA_CHECK(cudaGetLastError());
		FAST_CUDA_CHECK(cudaMemcpyAsync(h_W, d_W, (size_t)nc * C * oX * sizeof(float2), cudaMemcpyDeviceToHost, st));
		FAST_CUDA_CHECK(cudaMemcpyAsync(h_W + (size_t)P * C * oX, d_W + (size_t)P * C * oX, (size_t)nc * C * oX * sizeof(float2), cudaMemcpyDeviceToHost, st));
		FAST_CUDA_CHECK(cudaStreamSynchronize(st));
		auto tc = std::chrono::steady_clock::now();

		// unpack + remaining per-particle work (threads)
		#pragma omp parallel for num_threads(baseMLO->nr_threads) schedule(dynamic,1)
		for (int j = 0; j < nc; j++)
		{
			try
			{
				fastPrepUnpack(baseMLO, parts[c0 + j], h_W + (size_t)j * C * oX, h_W + (size_t)(P + j) * C * oX,
						h_spec + (size_t)j * (S + 1), N, C);
				fastPrepareParticleTail(baseMLO, parts[c0 + j]);
				perParticle(c0 + j);
			}
			catch (RelionError XE)
			{
				#pragma omp critical(fast_err)
				if (err == NULL) err = new RelionError(XE.msg, XE.file, XE.line);
			}
		}
		if (err != NULL) return;
		auto td = std::chrono::steady_clock::now();
		E->t_bprep_meta += std::chrono::duration<double>(tb - ta).count();
		E->t_bprep_gpu += std::chrono::duration<double>(tc - tb).count();
		E->t_bprep_unpack += std::chrono::duration<double>(td - tc).count();
		E->n_bprep += nc;
	}
}

// --------------------------------------------------------------------------------------------
// Phase C: fine pass + storeWeightedSums (replicates the ipass==1 branch of accDoExpectationOneParticle)
// --------------------------------------------------------------------------------------------
template <class MlClass>
void fastFinishParticle(MlClass *myInstance, MlOptimiser *baseMLO, FastParticle &fp, AccPtrFactory ptrFactory)
{
	OptimisationParamters &op = *fp.op;
	SamplingParameters &sp = fp.sp;
	int ibody = 0;

	IndexedDataArray FinePassWeights(ptrFactory);
	std::vector <IndexedDataArrayMask > FinePassClassMasks( std::vector <IndexedDataArrayMask >(baseMLO->mymodel.nr_classes, ptrFactory));
	ProjectionParams FineProjectionData( baseMLO->mymodel.nr_classes);

	int ipass = 1;
	sp.current_oversampling = baseMLO->adaptive_oversampling;
	sp.nr_dir = baseMLO->sampling.NrDirections(0, &op.pointer_dir_nonzeroprior);
	sp.nr_psi = baseMLO->sampling.NrPsiSamplings(0, &op.pointer_psi_nonzeroprior);
	sp.nr_trans = baseMLO->sampling.NrTranslationalSamplings();
	sp.nr_oversampled_rot = baseMLO->sampling.oversamplingFactorOrientations(sp.current_oversampling);
	sp.nr_oversampled_trans = baseMLO->sampling.oversamplingFactorTranslations(sp.current_oversampling);
	op.min_diff2 = 0.;

	FineProjectionData.orientationNumAllClasses = 0;
	for (int exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
	{
		if (exp_iclass > 0)
			FineProjectionData.class_idx[exp_iclass] = FineProjectionData.rots.size();
		FineProjectionData.class_entries[exp_iclass] = 0;
		FineProjectionData.orientationNumAllClasses += generateProjectionSetupFine(
				op, sp, baseMLO, exp_iclass, FineProjectionData);
	}

	size_t dataSize = FineProjectionData.orientationNumAllClasses*sp.nr_trans*sp.nr_oversampled_trans;
	FinePassWeights.setDataSize(dataSize);
	FinePassWeights.dual_alloc_all();

	getAllSquaredDifferencesFine<MlClass>(ipass, op, sp, baseMLO, myInstance, FinePassWeights, FinePassClassMasks, FineProjectionData, ptrFactory, ibody);
	FinePassWeights.weights.cpToHost();

	AccPtr<XFLOAT> Mweight = ptrFactory.make<XFLOAT>(); //DUMMY
	convertAllSquaredDifferencesToWeights<MlClass>(ipass, op, sp, baseMLO, myInstance, FinePassWeights, FinePassClassMasks, Mweight, ptrFactory, ibody);

	sp.current_image_size = baseMLO->mymodel.current_size;
	AccPtrBundle bundleSWS(ptrFactory.makeBundle());
	bundleSWS.setSize(2*(FineProjectionData.orientationNumAllClasses)*sizeof(unsigned long));
	bundleSWS.allAlloc();

	storeWeightedSums<MlClass>(op, sp, baseMLO, myInstance, FinePassWeights, FineProjectionData, FinePassClassMasks, ptrFactory, ibody, bundleSWS);

	FinePassWeights.dual_free_all();
}

// --------------------------------------------------------------------------------------------
// Dense route, CPU epilogue for one particle: replicates storeWeightedSums() from "SET METADATA"
// onwards, using the GPU-computed weight statistics.
// --------------------------------------------------------------------------------------------
inline void fastDenseEpilogue(MlOptimiser *baseMLO, FastParticle &fp, Engine &E, Engine::DenseResult &R)
{
	OptimisationParamters &op = *fp.op;
	SamplingParameters &sp = fp.sp;
	int ibody = 0;
	long int part_id = op.part_id;
	int group_id = baseMLO->mydata.getGroupId(part_id);
	int optics_group = baseMLO->mydata.getOpticsGroup(part_id);
	RFLOAT my_pixel_size = baseMLO->mydata.getImagePixelSize(part_id);
	int my_image_size = baseMLO->mydata.getOpticsImageSize(optics_group);

	// sampling parameters of the fine pass
	sp.current_oversampling = baseMLO->adaptive_oversampling;
	sp.nr_dir = baseMLO->sampling.NrDirections(0, &op.pointer_dir_nonzeroprior);
	sp.nr_psi = baseMLO->sampling.NrPsiSamplings(0, &op.pointer_psi_nonzeroprior);
	sp.nr_trans = baseMLO->sampling.NrTranslationalSamplings();
	sp.nr_oversampled_rot = baseMLO->sampling.oversamplingFactorOrientations(sp.current_oversampling);
	sp.nr_oversampled_trans = baseMLO->sampling.oversamplingFactorTranslations(sp.current_oversampling);
	sp.current_image_size = baseMLO->mymodel.current_size;

	// as at the end of convertAllSquaredDifferencesToWeights (fine pass)
	op.min_diff2 = R.cc ? (RFLOAT)R.cc_min_diff2 : (RFLOAT)R.min_diff2 + 50. - (RFLOAT)R.max_logw;
	op.sum_weight = R.sum_weight;
	op.max_weight = R.max_weight;
	op.significant_weight = R.sigw;
	op.max_index.fineIdx = R.fineIdx;

	// ---------------- collect2: offsets
	RFLOAT thr_wsum_sigma2_offset = 0.;
	RFLOAT thr_sumw_group = R.Wtot;
	{
		RFLOAT myprior_x = XX(op.prior), myprior_y = YY(op.prior);
		RFLOAT old_offset_x = XX(op.old_offset), old_offset_y = YY(op.old_offset);
		for (int t = 0; t < E.ntf; t++)
		{
			double xshift = old_offset_x + E.f_trans_x[t];
			double yshift = old_offset_y + E.f_trans_y[t];
			RFLOAT diffx = myprior_x - xshift;
			RFLOAT diffy = myprior_y - yshift;
			thr_wsum_sigma2_offset += my_pixel_size * my_pixel_size * (RFLOAT)R.Tsum[t] * (diffx*diffx + diffy*diffy);
		}
	}

	// ---------------- SET METADATA (identical to storeWeightedSums)
	std::vector<RFLOAT> oversampled_translations_x, oversampled_translations_y, oversampled_translations_z;
	std::vector< RFLOAT> oversampled_rot, oversampled_tilt, oversampled_psi;
	op.max_index.fineIndexToFineIndices(sp);
	baseMLO->sampling.getTranslationsInPixel(op.max_index.itrans, baseMLO->adaptive_oversampling, my_pixel_size,
			oversampled_translations_x, oversampled_translations_y, oversampled_translations_z, false);
	baseMLO->sampling.getOrientations(op.max_index.idir, op.max_index.ipsi, baseMLO->adaptive_oversampling, oversampled_rot, oversampled_tilt, oversampled_psi,
			op.pointer_dir_nonzeroprior, op.directions_prior, op.pointer_psi_nonzeroprior, op.psi_prior);
	RFLOAT rot = oversampled_rot[op.max_index.ioverrot];
	RFLOAT tilt = oversampled_tilt[op.max_index.ioverrot];
	RFLOAT psi = oversampled_psi[op.max_index.ioverrot];
	DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_ROT) = rot;
	DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_TILT) = tilt;
	DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_PSI) = psi;
	DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_XOFF) = XX(op.old_offset) + oversampled_translations_x[op.max_index.iovertrans];
	DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_YOFF) = YY(op.old_offset) + oversampled_translations_y[op.max_index.iovertrans];
	DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_CLASS) = (RFLOAT)op.max_index.iclass + 1;
	RFLOAT pmax = op.max_weight/op.sum_weight;
	if (pmax > 1)
	{
		std::cerr << " op.max_weight= " << op.max_weight << " op.sum_weight= " << op.sum_weight << std::endl;
		CRITICAL("Relion is finding a normalised probability greater than 1");
	}
	DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_PMAX) = pmax;

	// ---------------- wdiff2s -> sigma2_noise, norm and scale corrections
	RFLOAT exp_wsum_norm_correction = 0.;
	RFLOAT exp_wsum_scale_correction_AA = 0., exp_wsum_scale_correction_XA = 0.;
	RFLOAT thr_wsum_signal_product_spectra = 0., thr_wsum_reference_power_spectra = 0.;
	MultidimArray<RFLOAT> thr_wsum_sigma2_noise, thr_wsum_ctf2;
	thr_wsum_sigma2_noise.initZeros(baseMLO->image_full_size[optics_group]/2 + 1);
	thr_wsum_ctf2.initZeros(baseMLO->image_full_size[optics_group]/2 + 1);
	int nr_classes = baseMLO->mymodel.nr_classes;
	for (int p = 0; p < E.npf; p++)
	{
		int ires = E.f_ires[p];
		if (ires > -1)
		{
			if (baseMLO->do_scale_correction && !R.has_sums)
				for (int c = 0; c < nr_classes; c++)
					if (DIRECT_A1D_ELEM(baseMLO->mymodel.data_vs_prior_class[c], ires) > 3.)
					{
						exp_wsum_scale_correction_AA += R.AA[(size_t)c*E.npf + p];
						exp_wsum_scale_correction_XA += R.XA[(size_t)c*E.npf + p];
					}
			thr_wsum_sigma2_noise.data[ires] += (RFLOAT) R.S2[p];
			exp_wsum_norm_correction += (RFLOAT) R.S2[p];
		}
	}

	if (baseMLO->do_scale_correction && R.has_sums)
	{
		exp_wsum_scale_correction_AA += R.AAsum;
		exp_wsum_scale_correction_XA += R.XAsum;
	}

	// ---------------- store_post_gpu (identical to storeWeightedSums)
	RFLOAT thr_avg_norm_correction = 0.;
	RFLOAT thr_sum_dLL = 0., thr_sum_Pmax = 0.;
	for (unsigned long ires = baseMLO->image_current_size[optics_group] / 2 + 1;
	     ires < baseMLO->image_full_size[optics_group] / 2 + 1; ires++)
	{
		DIRECT_A1D_ELEM(thr_wsum_sigma2_noise, ires) += DIRECT_A1D_ELEM(op.power_img[0], ires);
		exp_wsum_norm_correction += DIRECT_A1D_ELEM(op.power_img[0], ires);
	}
	if (baseMLO->do_norm_correction && baseMLO->mymodel.nr_bodies == 1)
	{
		RFLOAT old_norm_correction = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_NORM);
		old_norm_correction /= baseMLO->mymodel.avg_norm_correction;
		RFLOAT normcorr = old_norm_correction * sqrt(exp_wsum_norm_correction * 2.);
		thr_avg_norm_correction += normcorr;
		DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_NORM) = normcorr;
		if (!((baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc) && normcorr > 10.)
		{
			std::cout << " WARNING: norm_correction= "<< normcorr << " for particle " << op.part_id
			          << "; Are your groups large enough? Or is the reference on the correct greyscale?" << std::endl;
		}
	}
	if (baseMLO->do_scale_correction)
	{
		exp_wsum_scale_correction_XA /= baseMLO->mymodel.scale_correction[group_id];
		exp_wsum_scale_correction_AA /= baseMLO->mymodel.scale_correction[group_id] * baseMLO->mymodel.scale_correction[group_id];
		thr_wsum_signal_product_spectra += exp_wsum_scale_correction_XA;
		thr_wsum_reference_power_spectra += exp_wsum_scale_correction_AA;
	}
	RFLOAT logsigma2 = 0.;
	RFLOAT remap_image_sizes = (baseMLO->mymodel.ori_size * baseMLO->mymodel.pixel_size) / (my_image_size * my_pixel_size);
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(baseMLO->Mresol_fine[optics_group])
	{
		int ires = DIRECT_MULTIDIM_ELEM(baseMLO->Mresol_fine[optics_group], n);
		int ires_remapped = ROUND(remap_image_sizes * ires);
		if (ires > 0 && ires_remapped < XSIZE(baseMLO->mymodel.sigma2_noise[optics_group]))
			logsigma2 += sp.nr_images * log( 2. * PI * DIRECT_A1D_ELEM(baseMLO->mymodel.sigma2_noise[optics_group], ires_remapped));
	}
	RFLOAT dLL = R.cc ? -op.min_diff2/sp.nr_images : log(op.sum_weight) - op.min_diff2 - logsigma2;
	DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_DLL) = dLL;
	thr_sum_dLL += dLL;
	thr_sum_Pmax += DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_PMAX);

	#pragma omp critical(AccMLO_global)
	{
		int my_image_size2 = baseMLO->mydata.getOpticsImageSize(optics_group);
		RFLOAT my_pixel_size2 = baseMLO->mydata.getOpticsPixelSize(optics_group);
		RFLOAT remap = (baseMLO->mymodel.ori_size * baseMLO->mymodel.pixel_size) / (my_image_size2 * my_pixel_size2);
		FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(thr_wsum_sigma2_noise)
		{
			int i_resam = ROUND(i * remap);
			if (i_resam < XSIZE(baseMLO->wsum_model.sigma2_noise[optics_group]))
			{
				DIRECT_A1D_ELEM(baseMLO->wsum_model.sigma2_noise[optics_group], i_resam) += DIRECT_A1D_ELEM(thr_wsum_sigma2_noise, i);
				DIRECT_A1D_ELEM(baseMLO->wsum_model.sumw_ctf2[optics_group], i_resam) += DIRECT_A1D_ELEM(thr_wsum_ctf2, i);
			}
		}
		baseMLO->wsum_model.sumw_group[optics_group] += thr_sumw_group;
		if (baseMLO->do_scale_correction)
		{
			baseMLO->wsum_model.wsum_signal_product[group_id] += thr_wsum_signal_product_spectra;
			baseMLO->wsum_model.wsum_reference_power[group_id] += thr_wsum_reference_power_spectra;
		}
		baseMLO->wsum_model.sigma2_offset += thr_wsum_sigma2_offset;
		if (baseMLO->do_norm_correction && baseMLO->mymodel.nr_bodies == 1)
			baseMLO->wsum_model.avg_norm_correction += thr_avg_norm_correction;
		baseMLO->wsum_model.LL += thr_sum_dLL;
		baseMLO->wsum_model.ave_Pmax += thr_sum_Pmax;
	}
}

// --------------------------------------------------------------------------------------------
// Local angular searches: coarse pass over per-particle prior orientations, then fine subset pass
// --------------------------------------------------------------------------------------------
inline void fastLocalBatch(MlOptimiser *baseMLO, Engine *E, std::vector<FastParticle> &parts, RelionError *&err)
{
	int B = parts.size();
	int nw = (E->nt + 31) / 32;
	Engine::LocalCoarse lc;
	lc.ebase.resize(B); lc.ne.resize(B);
	long tot = 0;
	for (int b = 0; b < B; b++) { lc.ebase[b] = tot; lc.ne[b] = parts[b].l_rot.size(); tot += lc.ne[b]; }
	lc.rot.reserve(tot); lc.tilt.reserve(tot); lc.psi.reserve(tot); lc.logpdf.reserve(tot);
	lc.ihid.reserve(tot); lc.idir.reserve(tot); lc.ipsi.reserve(tot); lc.dirid.reserve(tot);
	for (int b = 0; b < B; b++)
	{
		FastParticle &fp = parts[b];
		lc.rot.insert(lc.rot.end(), fp.l_rot.begin(), fp.l_rot.end());
		lc.tilt.insert(lc.tilt.end(), fp.l_tilt.begin(), fp.l_tilt.end());
		lc.psi.insert(lc.psi.end(), fp.l_psi.begin(), fp.l_psi.end());
		lc.logpdf.insert(lc.logpdf.end(), fp.l_logpdf.begin(), fp.l_logpdf.end());
		lc.ihid.insert(lc.ihid.end(), fp.l_ihid.begin(), fp.l_ihid.end());
		lc.idir.insert(lc.idir.end(), fp.l_idir.begin(), fp.l_idir.end());
		lc.ipsi.insert(lc.ipsi.end(), fp.l_ipsi.begin(), fp.l_ipsi.end());
		lc.dirid.insert(lc.dirid.end(), fp.l_dirid.begin(), fp.l_dirid.end());
	}
	if (!E->setupDense(baseMLO, baseMLO->fast_iteration_counter))
		REPORT_ERROR("fast refine: fine-pass setup failed for local searches");
	E->localCoarsePass(baseMLO, B, lc);
	for (int b = 0; b < B; b++)
	{
		if (lc.nsig[b] == 0)
		{
			CRITICAL(ERRNOSIGNIFS);
		}
		DIRECT_A2D_ELEM(baseMLO->exp_metadata, parts[b].op->metadata_offset, METADATA_NR_SIGN) = (RFLOAT) lc.nsig[b];
	}

	const char *dbg = getenv("RELION_FAST_LOCAL_DEBUG");
	if (dbg != NULL && atoi(dbg) == 1)
	{
		// Debug: use RELION's own fine pass + storeWeightedSums on the significance from our local coarse pass
		int nt_ = E->nt;
		for (int b = 0; b < B; b++)
		{
			OptimisationParamters &op = *parts[b].op;
			size_t hs = (size_t)baseMLO->mymodel.nr_classes * parts[b].sp.nr_dir * parts[b].sp.nr_psi * nt_;
			op.Mcoarse_significant.initZeros(hs);
			for (int k = 0; k < lc.ne[b]; k++)
			{
				long ke = lc.ebase[b] + k;
				for (int t = 0; t < nt_; t++)
					if ((lc.sigbits[(size_t)ke * nw + (t >> 5)] >> (t & 31)) & 1u)
						DIRECT_A1D_ELEM(op.Mcoarse_significant, (size_t)lc.ihid[ke] * nt_ + t) = true;
			}
		}
		#pragma omp parallel num_threads(baseMLO->nr_threads)
		{
			int tid = omp_get_thread_num();
			MlOptimiserCuda *acc = (MlOptimiserCuda*) baseMLO->gpuOptimisers[tid];
			cudaSetDevice(acc->device_id);
			AccPtrFactory ptrFactory(acc->allocator, cudaStreamPerThread);
			#pragma omp for schedule(dynamic,1)
			for (int b = 0; b < B; b++)
			{
				try { fastFinishParticle<MlOptimiserCuda>(acc, baseMLO, parts[b], ptrFactory); }
				catch (RelionError XE)
				{
					#pragma omp critical(fast_err)
					if (err == NULL) err = new RelionError(XE.msg, XE.file, XE.line);
				}
			}
		}
		return;
	}

	// Phase A2/A3: fine precalculation, packing and fine entries (threads)
	E->ensureDenseBuffers(B);
	std::vector<std::vector<XFLOAT> > peul(B);
	#pragma omp parallel num_threads(baseMLO->nr_threads)
	{
		#pragma omp for schedule(dynamic,1)
		for (int b = 0; b < B; b++)
		{
			try
			{
				FastParticle &fp = parts[b];
				OptimisationParamters &op = *fp.op;
				SamplingParameters &sp = fp.sp;
				std::vector<MultidimArray<Complex > > dummy;
				std::vector<std::vector<MultidimArray<Complex > > > dummy2;
				MultidimArray<RFLOAT> dummyRF;
				baseMLO->precalculateShiftedImagesCtfsAndInvSigma2s(false, false, op.part_id, baseMLO->adaptive_oversampling, op.metadata_offset,
						sp.itrans_min, sp.itrans_max, op.Fimg, dummy, op.Fctf, op.old_offset, dummy2, dummy2,
						op.local_Fctf, op.local_sqrtXi2, op.local_Minvsigma2, op.FstMulti, dummyRF);
				E->packDense(baseMLO, fp, b, b);
				// fine orientations: children of significant coarse orientations (as generateProjectionSetupFine)
				ProjectionParams pp;
				std::vector<RFLOAT> rots, tilts, psis;
				for (int k = 0; k < lc.ne[b]; k++)
				{
					long ke = lc.ebase[b] + k;
					bool any = false;
					for (int w = 0; w < nw; w++) if (lc.sigbits[(size_t)ke * nw + w]) { any = true; break; }
					if (!any) continue;
					baseMLO->sampling.getOrientations(lc.idir[ke], lc.ipsi[ke], baseMLO->adaptive_oversampling, rots, tilts, psis,
							op.pointer_dir_nonzeroprior, op.directions_prior, op.pointer_psi_nonzeroprior, op.psi_prior);
					for (int ior = 0; ior < (int)rots.size(); ior++)
					{
						pp.rots.push_back(rots[ior]); pp.tilts.push_back(tilts[ior]); pp.psis.push_back(psis[ior]);
						fp.f_ocpos.push_back(ke); fp.f_ior.push_back(ior);
					}
				}
				peul[b].resize(pp.rots.size() * 9);
				Matrix2D<RFLOAT> MBL, MBR;
				if (pp.rots.size() > 0)
					generateEulerMatrices(pp, peul[b].data(), true, MBL, MBR);
			}
			catch (RelionError XE)
			{
				#pragma omp critical(fast_err)
				if (err == NULL) err = new RelionError(XE.msg, XE.file, XE.line);
			}
		}
	}
	if (err != NULL) return;

	// Concatenate fine entries
	Engine::LocalFine lf;
	lf.ebase.resize(B); lf.ne.resize(B);
	long fe = 0;
	for (int b = 0; b < B; b++)
	{
		FastParticle &fp = parts[b];
		lf.ebase[b] = fe;
		lf.ne[b] = fp.f_ocpos.size();
		for (size_t j = 0; j < fp.f_ocpos.size(); j++, fe++)
		{
			long ke = fp.f_ocpos[j];
			lf.part.push_back(b);
			lf.orient.push_back(fe);
			lf.ocpos.push_back(ke);
			lf.ior.push_back(fp.f_ior[j]);
			lf.ihid.push_back(lc.ihid[ke]);
			lf.dirid.push_back(lc.dirid[ke]);   // iclass = 0
			lf.logpdf.push_back(lc.logpdf[ke]);
			lf.pdfzero.push_back(0);
		}
		lf.eulers.insert(lf.eulers.end(), peul[b].begin(), peul[b].end());
	}
	lf.tcbits = lc.sigbits;

	std::vector<Engine::DenseResult> sres;
	E->subsetPass(baseMLO, 0, B, sres, &lf);
	#pragma omp parallel num_threads(baseMLO->nr_threads)
	{
		#pragma omp for schedule(dynamic,1)
		for (int b = 0; b < B; b++)
		{
			try
			{
				fastDenseEpilogue(baseMLO, parts[b], *E, sres[b]);
			}
			catch (RelionError XE)
			{
				#pragma omp critical(fast_err)
				if (err == NULL) err = new RelionError(XE.msg, XE.file, XE.line);
			}
		}
	}
	if (err != NULL) return;
	#pragma omp critical(AccMLO_global)
	E->flushDirectionWeights(baseMLO);
	E->dense_used = true;
}

// --------------------------------------------------------------------------------------------
// Batch driver
// --------------------------------------------------------------------------------------------
template <class MlClass>
void fastExpectationSomeParticles(MlOptimiser *baseMLO, long int my_first_part_id, long int my_last_part_id)
{
	MlClass *acc0 = (MlClass*) baseMLO->gpuOptimisers[0];
	if (baseMLO->fastEngine == NULL)
	{
		Engine *E = new Engine(acc0->device_id);
		baseMLO->fastEngine = (void*) E;
	}
	Engine *E = (Engine*) baseMLO->fastEngine;
	E->verb = 0;
	E->dense_verb = baseMLO->fast_verb;
	E->engine_reserve_bytes = baseMLO->fast_gpu_reserve_bytes;

	int B = my_last_part_id - my_first_part_id + 1;
	std::vector<FastParticle> parts(B);
	for (int i = 0; i < B; i++)
		parts[i].part_id_sorted = my_first_part_id + i;

	// Per-iteration setup (bank etc.)
	FAST_CUDA_CHECK(cudaSetDevice(acc0->device_id));
	E->setupIteration<MlClass>(baseMLO, acc0, baseMLO->fast_iteration_counter);
	E->ensureBatchBuffers(B);

	RelionError *err = NULL;
	auto t0 = std::chrono::steady_clock::now();
	// ---------------- Phase A
	auto afterPrep = [&](int i)
	{
		auto tq1 = std::chrono::steady_clock::now();
		E->packParticle(baseMLO, parts[i], i);
		auto tq2 = std::chrono::steady_clock::now();
		#pragma omp atomic
		E->t_q_pack += std::chrono::duration<double>(tq2 - tq1).count();
		if (E->local_mode)
		{
			// coarse orientations with non-zero prior, in AccProjectorPlan order (idir outer, ipsi inner)
			FastParticle &fp = parts[i];
			OptimisationParamters &op = *fp.op;
			long nr_dir = fp.sp.nr_dir, nr_psi = fp.sp.nr_psi;
			for (long idir = 0, iorient = 0; idir < nr_dir; idir++)
				for (long ipsi = 0; ipsi < nr_psi; ipsi++, iorient++)
				{
					RFLOAT pdf = op.directions_prior[idir] * op.psi_prior[ipsi];
					if (!(pdf > 0.)) continue;
					long gdir = op.pointer_dir_nonzeroprior[idir], gpsi = op.pointer_psi_nonzeroprior[ipsi];
					fp.l_rot.push_back(baseMLO->sampling.rot_angles[gdir]);
					fp.l_tilt.push_back(baseMLO->sampling.tilt_angles[gdir]);
					fp.l_psi.push_back(baseMLO->sampling.psi_angles[gpsi]);
					fp.l_logpdf.push_back((XFLOAT) log(pdf));
					fp.l_ihid.push_back(iorient);          // iclass = 0
					fp.l_idir.push_back(idir); fp.l_ipsi.push_back(ipsi);
					fp.l_dirid.push_back(gdir);
				}
		}
	};
	if (fastBatchedPrepSupported(baseMLO))
	{
		fastBatchedPrep(baseMLO, E, parts, err, afterPrep);
	}
	else
	{
		#pragma omp parallel num_threads(baseMLO->nr_threads)
		{
			int tid = omp_get_thread_num();
			MlClass *acc = (MlClass*) baseMLO->gpuOptimisers[tid];
			cudaSetDevice(acc->device_id);
			AccPtrFactory ptrFactory(acc->allocator, cudaStreamPerThread);
			#pragma omp for schedule(dynamic,1)
			for (int i = 0; i < B; i++)
			{
				try
				{
					auto tq0 = std::chrono::steady_clock::now();
					fastPrepareParticle<MlClass>(acc, baseMLO, parts[i], ptrFactory);
					auto tq1 = std::chrono::steady_clock::now();
					#pragma omp atomic
					E->t_q_gft += std::chrono::duration<double>(tq1 - tq0).count();
					afterPrep(i);
				}
				catch (RelionError XE)
				{
					#pragma omp critical(fast_err)
					if (err == NULL) err = new RelionError(XE.msg, XE.file, XE.line);
				}
			}
		}
	}
	if (err != NULL) throw *err;
	auto t1 = std::chrono::steady_clock::now();

	if (E->local_mode)
	{
		fastLocalBatch(baseMLO, E, parts, err);
		for (int i = 0; i < B; i++)
			delete parts[i].op;
		if (err != NULL) throw *err;
		auto t3l = std::chrono::steady_clock::now();
		E->t_prep += std::chrono::duration<double>(t1 - t0).count();
		E->t_finish += std::chrono::duration<double>(t3l - t1).count();
		E->n_particles += B;
		return;
	}

	// ---------------- Phase B
	E->coarsePass(baseMLO, parts);
	for (int i = 0; i < B; i++)
	{
		OptimisationParamters &op = *parts[i].op;
		unsigned int nsig = E->h_count.as<unsigned int>()[i];
		if (nsig == 0)
		{
			CRITICAL(ERRNOSIGNIFS);
		}
		if (baseMLO->mymodel.nr_bodies == 1)
			DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_NR_SIGN) = (RFLOAT) nsig;
	}
	auto t2 = std::chrono::steady_clock::now();

	// ---------------- Dense route (broad posteriors) and subset route (peaked posteriors)
	std::vector<char> is_done(B, 0);
	bool fine_ok = (E->dense_enabled || E->subset_enabled) && Engine::denseSupported(baseMLO)
	               && E->setupDense(baseMLO, baseMLO->fast_iteration_counter);
	if (fine_ok)
	{
		bool use_subset = E->subset_enabled && Engine::subsetSupported(baseMLO);
		// Several classes: the subset route replaces RELION's per-particle fine pass, i.e. when the dense route cannot
		// take every particle (more than dense_all_max_orient fine orientations, e.g. healpix order 3), or with --maxsig
		// (at most maxsig significant coarse samples per particle: the dense route would compute all fine orientations)
		if (use_subset && baseMLO->mymodel.nr_classes > 1 && E->dense_enabled && E->nof <= E->dense_all_max_orient &&
		    baseMLO->maximum_significants <= 0)
			use_subset = false;
		// The dense route costs ~ (all fine orientations) per particle, the subset route ~ (significant ones):
		// only use the dense route when a sizeable fraction of all coarse samples is significant.
		long thr = E->dense_threshold;
		if (use_subset && E->dense_threshold_auto)
			thr = std::max(thr, (long)(E->dense_auto_fraction * (double)E->no * (double)E->nt));
		// Without the subset route (several classes, e.g. 2D classification), a moderate number of fine orientations makes
		// the dense route cheaper than RELION's per-particle fine pass for every particle
		if (!use_subset && E->dense_enabled && E->nof <= E->dense_all_max_orient)
			thr = 0;
		// Particles whose subset route would need more than subset_max_bytes for the projections of their significant
		// fine orientations (very broad posteriors just below the threshold) also go to the dense route
		std::vector<int> occ;
		if (use_subset && E->dense_enabled)
			E->countSignificantOrientations(B, occ);
		const size_t bytes_per_oc = (size_t)E->nor * E->ldkf * sizeof(float);
		long nr_rerouted = 0;
		auto toDense = [&](int i) {
			return E->dense_enabled && ((long)E->h_count.as<unsigned int>()[i] >= thr ||
					(!occ.empty() && (size_t)occ[i] * bytes_per_oc > E->subset_max_bytes));
		};
		std::vector<int> order;   // packed id -> batch index (dense particles first)
		for (int i = 0; i < B; i++)
			if (toDense(i))
			{
				order.push_back(i);
				if ((long)E->h_count.as<unsigned int>()[i] < thr) nr_rerouted++;
			}
		E->n_rerouted += nr_rerouted;
		int nd = order.size();
		E->dense_half_split = -1;
		if (E->dense_halves > 1 && nd > 0)
		{
			std::stable_partition(order.begin(), order.end(), [&](int i) { return (parts[i].op->part_id % 2) == 0; });
			int nh0 = 0;
			for (int k = 0; k < nd; k++) if ((parts[order[k]].op->part_id % 2) == 0) nh0++;
			E->dense_half_split = nh0;
		}
		if (use_subset)
			for (int i = 0; i < B; i++)
				if (!toDense(i))
					order.push_back(i);
		int np = order.size();
		if (np > 0)
		{
			auto ta2 = std::chrono::steady_clock::now();
			E->ensureDenseBuffers(np);
			// Phase A2: fine-size precalculation and packing
			#pragma omp parallel num_threads(baseMLO->nr_threads)
			{
				#pragma omp for schedule(dynamic,1)
				for (int k = 0; k < np; k++)
				{
					try
					{
						FastParticle &fp = parts[order[k]];
						OptimisationParamters &op = *fp.op;
						SamplingParameters &sp = fp.sp;
						std::vector<MultidimArray<Complex > > dummy;
						std::vector<std::vector<MultidimArray<Complex > > > dummy2;
						MultidimArray<RFLOAT> dummyRF;
						baseMLO->precalculateShiftedImagesCtfsAndInvSigma2s(false, false, op.part_id, baseMLO->adaptive_oversampling, op.metadata_offset,
								sp.itrans_min, sp.itrans_max, op.Fimg, dummy, op.Fctf, op.old_offset, dummy2, dummy2,
								op.local_Fctf, op.local_sqrtXi2, op.local_Minvsigma2, op.FstMulti, dummyRF);
						E->packDense(baseMLO, fp, k, order[k]);
					}
					catch (RelionError XE)
					{
						#pragma omp critical(fast_err)
						if (err == NULL) err = new RelionError(XE.msg, XE.file, XE.line);
					}
				}
			}
			if (err != NULL) throw *err;
			E->t_prep2 += std::chrono::duration<double>(std::chrono::steady_clock::now() - ta2).count();
			std::vector<Engine::DenseResult> dres, sres;
			if (nd > 0) E->densePass(baseMLO, nd, dres);
			if (np > nd) E->subsetPass(baseMLO, nd, np - nd, sres);
			auto tep = std::chrono::steady_clock::now();
			#pragma omp parallel num_threads(baseMLO->nr_threads)
			{
				#pragma omp for schedule(dynamic,1)
				for (int k = 0; k < np; k++)
				{
					try
					{
						fastDenseEpilogue(baseMLO, parts[order[k]], *E, (k < nd) ? dres[k] : sres[k - nd]);
					}
					catch (RelionError XE)
					{
						#pragma omp critical(fast_err)
						if (err == NULL) err = new RelionError(XE.msg, XE.file, XE.line);
					}
				}
			}
			if (err != NULL) throw *err;
			#pragma omp critical(AccMLO_global)
			E->flushDirectionWeights(baseMLO);
			E->t_epi += std::chrono::duration<double>(std::chrono::steady_clock::now() - tep).count();
			for (int k = 0; k < np; k++) is_done[order[k]] = 1;
			if (np > nd) E->dense_used = true;   // make sure finalise() runs (also for subset-only iterations)
		}
	}
	auto t2b = std::chrono::steady_clock::now();

	// ---------------- Phase C: standard fine pass + storeWeightedSums for the remaining particles
	for (int i = 0; i < B; i++)
		if (!is_done[i])
			E->getMask(i, parts[i].op->Mcoarse_significant);
	#pragma omp parallel num_threads(baseMLO->nr_threads)
	{
		int tid = omp_get_thread_num();
		MlClass *acc = (MlClass*) baseMLO->gpuOptimisers[tid];
		cudaSetDevice(acc->device_id);
		AccPtrFactory ptrFactory(acc->allocator, cudaStreamPerThread);
		#pragma omp for schedule(dynamic,1)
		for (int i = 0; i < B; i++)
		{
			if (is_done[i]) continue;
			try
			{
				fastFinishParticle<MlClass>(acc, baseMLO, parts[i], ptrFactory);
			}
			catch (RelionError XE)
			{
				#pragma omp critical(fast_err)
				if (err == NULL) err = new RelionError(XE.msg, XE.file, XE.line);
			}
		}
	}
	for (int i = 0; i < B; i++)
		delete parts[i].op;
	if (err != NULL) throw *err;
	auto t3 = std::chrono::steady_clock::now();

	E->t_prep += std::chrono::duration<double>(t1 - t0).count();
	E->t_coarse += std::chrono::duration<double>(t2 - t1).count();
	E->t_finish += std::chrono::duration<double>(t3 - t2b).count();
	E->n_particles += B;
}

} // namespace FastRefine

// ------------------------------------------------------------------------------------------------
// Public entry points (declared in cuda_fast_expectation.h)
// ------------------------------------------------------------------------------------------------
bool fastCudaSupported(MlOptimiser *baseMLO, std::string &why)
{
	if (!baseMLO->do_gpu) { why = "not using GPU"; return false; }
	if (baseMLO->mymodel.nr_bodies != 1) { why = "multi-body"; return false; }
	if (baseMLO->mydata.is_tomo) { why = "subtomogram data"; return false; }
	if (baseMLO->mymodel.data_dim != 2 || (baseMLO->mymodel.ref_dim != 3 && baseMLO->mymodel.ref_dim != 2)) { why = "not 2D images vs 2D/3D references"; return false; }
	if (baseMLO->do_helical_refine) { why = "helical refinement"; return false; }
	if (baseMLO->do_skip_align || baseMLO->do_skip_rotate || baseMLO->do_only_sample_tilt) { why = "skip-align/rotate"; return false; }
	if ((baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc)
	{
		const char *e = getenv("RELION_FAST_CC");
		bool fast_cc = (e == NULL) ? true : (atoi(e) != 0);
		if (!fast_cc) { why = "cross-correlation iteration (disabled)"; return false; }
		if (baseMLO->mymodel.nr_classes != 1 || baseMLO->mymodel.orientational_prior_mode != NOPRIOR ||
		    !FastRefine::Engine::subsetSupported(baseMLO))
			{ why = "cross-correlation iteration with unsupported options"; return false; }
		for (long idir = 0; idir < baseMLO->sampling.NrDirections(0, NULL); idir++)
			if (!(DIRECT_MULTIDIM_ELEM(baseMLO->mymodel.pdf_direction[0], idir) > 0.))
				{ why = "cross-correlation iteration with zero direction priors"; return false; }
	}
	if (baseMLO->adaptive_oversampling < 1) { why = "no adaptive oversampling"; return false; }
	if (baseMLO->mymodel.orientational_prior_mode != NOPRIOR)
	{
		const char *e = getenv("RELION_FAST_LOCAL");
		bool fast_local = (e == NULL) ? true : (atoi(e) != 0);
		if (!fast_local) { why = "local angular searches (disabled)"; return false; }
		if (baseMLO->mymodel.nr_classes != 1) { why = "local angular searches with multiple classes"; return false; }
		if (!FastRefine::Engine::subsetSupported(baseMLO)) { why = "local angular searches with unsupported options"; return false; }
		if (baseMLO->maximum_significants > 0) { why = "local angular searches with maximum significants"; return false; }
	}
	if (baseMLO->do_generate_seeds && ((baseMLO->do_firstiter_cc && baseMLO->iter == 2) || (!baseMLO->do_firstiter_cc && baseMLO->iter == 1)))
		{ why = "seed generation iteration"; return false; }
	if (baseMLO->is_som_iter || baseMLO->do_som) { why = "SOM"; return false; }
	if (baseMLO->has_converged && baseMLO->do_use_reconstruct_images) { why = "reconstruct images"; return false; }
	if (baseMLO->mymodel.nr_classes < 1) { why = "no classes"; return false; }
	// All optics groups need identical image geometry and no magnification corrections
	int nog = baseMLO->mydata.numberOfOpticsGroups();
	for (int og = 0; og < nog; og++)
	{
		if (baseMLO->image_full_size[og] != baseMLO->image_full_size[0] ||
		    baseMLO->image_coarse_size[og] != baseMLO->image_coarse_size[0] ||
		    baseMLO->image_current_size[og] != baseMLO->image_current_size[0] ||
		    fabs(baseMLO->mydata.getOpticsPixelSize(og) - baseMLO->mydata.getOpticsPixelSize(0)) > 1e-6)
			{ why = "optics groups with different image geometry"; return false; }
		Matrix2D<RFLOAT> mag;
		mag.initIdentity(3);
		mag = baseMLO->mydata.obsModel.applyAnisoMag(mag, og);
		mag = baseMLO->mydata.obsModel.applyScaleDifference(mag, og, baseMLO->mymodel.ori_size, baseMLO->mymodel.pixel_size);
		if (!mag.isIdentity()) { why = "anisotropic magnification / scale differences"; return false; }
	}
	why = "";
	return true;
}

void fastCudaExpectationSomeParticles(MlOptimiser *baseMLO, long int my_first_part_id, long int my_last_part_id)
{
	FastRefine::fastExpectationSomeParticles<MlOptimiserCuda>(baseMLO, my_first_part_id, my_last_part_id);
}

void fastCudaPrintStats(MlOptimiser *baseMLO)
{
	if (baseMLO->fastEngine == NULL) return;
	FastRefine::Engine *E = (FastRefine::Engine*) baseMLO->fastEngine;
	if (E->bp_stat_particles > 0)
		std::cout << " Fast refine subset backprojection: particles= " << E->bp_stat_particles << " fine entries= " << E->bp_stat_entries
		          << " with non-zero weight= " << E->bp_stat_nonzero << std::endl;
	std::cout << " Fast refine prep detail: per-particle getFourierTransformsAndCtfs= " << E->t_q_gft_inner
	          << " thread-s, prepare(total)= " << E->t_q_gft << " thread-s, pack= " << E->t_q_pack << " thread-s; batched prep: meta+read= "
	          << E->t_bprep_meta << " s, gpu= " << E->t_bprep_gpu << " s, unpack+precalc+pack= " << E->t_bprep_unpack << " s ("
	          << E->n_bprep << " particles)" << std::endl;
	std::cout << " Fast refine timings (rank-local, cumulative): prep= " << E->t_prep << " s, prep2= " << E->t_prep2
	          << " s, epilogue= " << E->t_epi << " s, localcoarse= " << E->t_localcoarse << " s, coarse(GPU)= " << E->t_coarse
	          << " s, dense= " << E->t_dense << " s (" << E->n_dense << " particles, " << E->n_rerouted << " for memory), subset= " << E->t_subset << " s (" << E->n_subset
	          << " particles), standard fine+store= " << E->t_finish
	          << " s, banks= " << E->t_bank << " s, particles= " << E->n_particles << std::endl;
}

void fastCudaFinaliseExpectation(MlOptimiser *baseMLO)
{
	if (baseMLO->fastEngine == NULL) return;
	FastRefine::Engine *E = (FastRefine::Engine*) baseMLO->fastEngine;
	E->finaliseDense(baseMLO);
	if ((baseMLO->fast_verb > 0 || baseMLO->verb > 0) && fastVerbose())
		fastCudaPrintStats(baseMLO);
	const char *env = getenv("RELION_FAST_KEEP_GPU_BUFFERS");
	if (env == NULL || atoi(env) == 0)
		E->releaseDeviceMemory();
}

int fastCudaDevice(MlOptimiser *baseMLO)
{
	if (baseMLO->fastEngine == NULL) return -1;
	return ((FastRefine::Engine*)baseMLO->fastEngine)->device_id;
}

void fastCudaFreeEngine(MlOptimiser *baseMLO)
{
	if (baseMLO->fastEngine == NULL) return;
	delete (FastRefine::Engine*) baseMLO->fastEngine;
	baseMLO->fastEngine = NULL;
}

#endif
