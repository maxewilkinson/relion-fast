/*
 * relion_run_motioncorr_fast(_mpi): host side of the GPU implementation of RELION's own motion correction.
 *
 * MotioncorrRunner::runFast() replaces the per-movie loop of run() when fast_mode is set (only by the fast
 * binaries). Each rank runs a three-stage pipeline:
 *   reader thread : reads whole movie files into pinned memory with several parallel streams (prefetching);
 *   main thread   : parses the EER/TIFF container in memory and runs the motion correction on the GPU
 *                   (FastMCEngine, src/acc/cuda/cuda_motioncorr_fast.cu), following executeOwnMotionCorrection;
 *   writer thread : writes the corrected micrograph, power spectrum, log, model STAR file and shift plot.
 * Outputs have the same names and formats as those of relion_run_motioncorr --use_own.
 */
#include "src/motioncorr_runner.h"
#include "src/micrograph_model.h"
#include "src/matrix2d.h"
#include "src/matrix1d.h"
#include "src/renderEER.h"
#include "src/pipeline_control.h"
#include "src/args.h"
#include <omp.h>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <memory>
#include <chrono>
#include <sstream>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/file.h>
#include <cstring>
#include <csignal>
#include <glob.h>

#ifdef _CUDA_ENABLED
#include "src/acc/cuda/cuda_motioncorr_fast.h"
#endif

namespace
{

// SIGTERM (SLURM wall-time limit, scancel): report the job as failed to the pipeline, so that it is not shown as
// running forever (and can be continued: only the movies not yet done are corrected)
char g_mc_failure_file[4096] = {0};
void mcOnTerminate(int sig)
{
	if (g_mc_failure_file[0] != 0)
	{
		const int fd = open(g_mc_failure_file, O_CREAT | O_WRONLY, 0644);
		if (fd >= 0) close(fd);
	}
	const char msg[] = "\n relion_run_motioncorr_fast: terminated (e.g. wall-time limit or scancel). Continue the job to correct the remaining movies.\n";
	if (write(2, msg, sizeof(msg) - 1) < 0) {}
	signal(sig, SIG_DFL);
	raise(sig);
}

double mcNow()
{
	return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int mcEnvInt(const char *name, int def)
{
	const char *e = getenv(name);
	return (e && *e) ? atoi(e) : def;
}

bool mcVerbose()
{
	return mcEnvInt("RELION_FAST_VERBOSE", 0) > 0;
}

// ------------------------------------------------------------------------------------------------
// In-memory parsing of EER files in TIFF / BigTIFF containers (little endian), as EERRenderer::read
// ------------------------------------------------------------------------------------------------
struct EERInfo
{
	int width = 0, height = 0, rle_bits = 0, subpixel_bits = 0, nframes = 0;
	std::vector<long long> start, size;   // per frame: byte offset and size of its (single, or compacted) strip data
	std::string error;
};

template <typename T> T mcRead(const unsigned char *b, size_t off)
{
	T v;
	memcpy(&v, b + off, sizeof(T));
	return v;
}

// Compacts multi-strip frames into a new buffer; returns false on malformed input
bool parseEER(unsigned char *buf, size_t bytes, EERInfo &info, std::vector<unsigned char> &compacted, bool &use_compacted)
{
	use_compacted = false;
	if (bytes < 16 || buf[0] != 'I' || buf[1] != 'I') { info.error = "not a little-endian TIFF file"; return false; }
	const unsigned short magic = mcRead<unsigned short>(buf, 2);
	const bool big = (magic == 43);
	if (magic != 42 && magic != 43) { info.error = "not a TIFF file"; return false; }
	unsigned long long off = big ? mcRead<unsigned long long>(buf, 8) : mcRead<unsigned int>(buf, 4);
	const int entry_size = big ? 20 : 12;
	const int inline_bytes = big ? 8 : 4;

	auto typeSize = [](int type) -> int {
		switch (type) { case 1: case 2: case 6: case 7: return 1; case 3: case 8: return 2; case 4: case 9: case 11: return 4;
		                case 16: case 17: case 18: case 5: case 10: case 12: return 8; default: return 0; }
	};

	std::vector<std::vector<std::pair<unsigned long long, unsigned long long> > > strips;
	bool first = true;
	unsigned short compression = 0;
	long long rle_tag = -1, sub_h = -1, sub_v = -1;
	while (off != 0)
	{
		if (off + (big ? 8 : 2) > bytes) { info.error = "TIFF directory out of range"; return false; }
		const unsigned long long n = big ? mcRead<unsigned long long>(buf, off) : mcRead<unsigned short>(buf, off);
		const size_t ent0 = off + (big ? 8 : 2);
		if (ent0 + n * entry_size + (big ? 8 : 4) > bytes) { info.error = "TIFF directory out of range"; return false; }
		std::vector<unsigned long long> offsets, counts;
		for (unsigned long long i = 0; i < n; i++)
		{
			const size_t e = ent0 + i * entry_size;
			const unsigned short tag = mcRead<unsigned short>(buf, e), type = mcRead<unsigned short>(buf, e + 2);
			const unsigned long long count = big ? mcRead<unsigned long long>(buf, e + 4) : mcRead<unsigned int>(buf, e + 4);
			const int ts = typeSize(type);
			if (ts == 0) continue;
			const size_t voff = e + (big ? 12 : 8);
			size_t data = voff;
			if (count * ts > (unsigned long long)inline_bytes)
				data = big ? mcRead<unsigned long long>(buf, voff) : mcRead<unsigned int>(buf, voff);
			if (data + count * ts > bytes) { info.error = "TIFF tag out of range"; return false; }
			auto value = [&](unsigned long long k) -> unsigned long long {
				const size_t p = data + k * ts;
				if (ts == 1) return buf[p];
				if (ts == 2) return mcRead<unsigned short>(buf, p);
				if (ts == 4) return mcRead<unsigned int>(buf, p);
				return mcRead<unsigned long long>(buf, p);
			};
			if (tag == 273 || tag == 279)
			{
				std::vector<unsigned long long> &dst = (tag == 273) ? offsets : counts;
				dst.resize(count);
				for (unsigned long long k = 0; k < count; k++) dst[k] = value(k);
			}
			else if (first)
			{
				if (tag == 256) info.width = value(0);
				else if (tag == 257) info.height = value(0);
				else if (tag == 259) compression = value(0);
				else if (tag == 65007) rle_tag = value(0);
				else if (tag == 65008) sub_h = value(0);
				else if (tag == 65009) sub_v = value(0);
			}
		}
		if (offsets.size() != counts.size() || offsets.empty()) { info.error = "TIFF directory without strips"; return false; }
		std::vector<std::pair<unsigned long long, unsigned long long> > fs;
		for (size_t k = 0; k < offsets.size(); k++)
		{
			if (offsets[k] + counts[k] > bytes) { info.error = "TIFF strip out of range"; return false; }
			fs.push_back(std::make_pair(offsets[k], counts[k]));
		}
		strips.push_back(fs);
		first = false;
		const size_t next = ent0 + n * entry_size;
		off = big ? mcRead<unsigned long long>(buf, next) : mcRead<unsigned int>(buf, next);
		if (strips.size() > 1000000) { info.error = "too many TIFF directories"; return false; }
	}

	// EERRenderer: TIFF_COMPRESSION_EER8bit = 65000, EER7bit = 65001, EERDetailed = 65002
	if (compression == 65000) { info.rle_bits = 8; info.subpixel_bits = 4; }
	else if (compression == 65001) { info.rle_bits = 7; info.subpixel_bits = 4; }
	else if (compression == 65002)
	{
		if (sub_v < 0) sub_v = sub_h;
		if (rle_tag != 7 || sub_h != sub_v || sub_h != 1) { info.error = "unsupported EER compression scheme"; return false; }
		info.rle_bits = 7;
		info.subpixel_bits = 1 << sub_h;
	}
	else { info.error = "unknown EER compression " + integerToString(compression); return false; }
	if (info.width != info.height || (info.width != 4096 && info.width != 2048)) { info.error = "only 4096x4096 or 2048x2048 EER movies are supported"; return false; }

	info.nframes = strips.size();
	info.start.resize(info.nframes);
	info.size.resize(info.nframes);
	bool single = true;
	for (int f = 0; f < info.nframes; f++)
		if (strips[f].size() != 1) single = false;
	if (single)
	{
		for (int f = 0; f < info.nframes; f++) { info.start[f] = strips[f][0].first; info.size[f] = strips[f][0].second; }
		return true;
	}
	// As EERRenderer::lazyReadFrames: concatenate the strips of each frame
	size_t total = 0;
	for (int f = 0; f < info.nframes; f++) for (auto &s : strips[f]) total += s.second;
	compacted.resize(total + 16, 0);
	size_t pos = 0;
	for (int f = 0; f < info.nframes; f++)
	{
		info.start[f] = pos;
		for (auto &s : strips[f]) { memcpy(compacted.data() + pos, buf + s.first, s.second); pos += s.second; }
		info.size[f] = pos - info.start[f];
	}
	use_compacted = true;
	return true;
}

// ------------------------------------------------------------------------------------------------
// Pipeline data
// ------------------------------------------------------------------------------------------------
struct MovieSlot
{
	long int imic = -1;
	unsigned char *buf = NULL;
	size_t cap = 0, bytes = 0;
	bool pinned = false;
	bool is_eer = false;
	// MRC / TIFF movies: frames decoded by the reader (RELION's readers), stored as uint8 / uint16 / float (host_type 1/2/4)
	int host_type = 0, fnx = 0, fny = 0, fnn = 0;
	std::vector<int> frames;
	// TIFF movies: the whole file, decoded from memory
	std::vector<unsigned char> raw;
	std::string error;
	double t_read = 0;
};

bool mcEnsureSlot(MovieSlot &slot, size_t bytes)
{
	if (bytes + 64 <= slot.cap) return true;
#ifdef _CUDA_ENABLED
	if (slot.pinned) fastMCHostFree(slot.buf); else free(slot.buf);
	const size_t cap = bytes + bytes / 8 + 64;
	slot.buf = (unsigned char*)fastMCHostAlloc(cap);
	slot.pinned = slot.buf != NULL;
	if (!slot.buf) slot.buf = (unsigned char*)malloc(cap);
	slot.cap = slot.buf ? cap : 0;
#endif
	return slot.buf != NULL;
}

// Reads [0, size) of an open file into buf with nthreads parallel streams of large reads
bool mcPreadAll(int fd, unsigned char *buf, size_t size, int nthreads)
{
	nthreads = std::max(1, std::min<int>(nthreads, (int)(size / (8 << 20)) + 1));
	std::vector<std::thread> th;
	std::vector<int> ok(nthreads, 1);
	for (int t = 0; t < nthreads; t++)
		th.push_back(std::thread([&, t]() {
			size_t a = size * t / nthreads, b = size * (t + 1) / nthreads;
			while (a < b)
			{
				ssize_t r = pread(fd, buf + a, std::min<size_t>(b - a, 16 << 20), a);
				if (r <= 0) { ok[t] = 0; return; }
				a += r;
			}
		}));
	for (auto &t : th) t.join();
	for (int t = 0; t < nthreads; t++)
		if (!ok[t]) return false;
	return true;
}

// TIFF movies are read whole into memory with a few large reads and decoded from there, with RELION's TIFF decoder
// (readTIFF, as when reading from the file). Reading from the file reopens it and walks its directories for every
// frame: many small reads, which became the limit on NFS when several nodes read at once (K3 TIFF on /ifs, 4 array
// tasks: 2.0-2.2 s/movie instead of 0.8, while plain reads gave each node 470 MB/s). RELION_FAST_MC_TIFF_IN_MEMORY=0
// reads from the file as before.
bool mcTiffInMemory(const FileName &fn)
{
	static const bool on = mcEnvInt("RELION_FAST_MC_TIFF_IN_MEMORY", 1) != 0;
	FileName ext = fn.getFileFormat();
	if (ext == "gain") ext = "tif";   // as fImageHandler::openFile
	// plain file names only (no "n@stack", "file:tif" or "%" forms)
	return on && ext.contains("tif") && fn == fn.removeFileFormat() && fn.find_first_of("@%") == std::string::npos;
}

bool mcReadWholeFile(const FileName &fn, std::vector<unsigned char> &raw, size_t &size, int nthreads, std::string &error)
{
	int fd = open(fn.c_str(), O_RDONLY);
	if (fd < 0) { error = "Failed to open " + fn; return false; }
	struct stat stt;
	if (fstat(fd, &stt) != 0) { close(fd); error = "Failed to stat " + fn; return false; }
	size = stt.st_size;
	if (raw.size() < size + 1) raw.resize(size + size / 8 + 1);
	const bool ok = mcPreadAll(fd, raw.data(), size, nthreads);
	close(fd);
	if (!ok) { error = "Failed to read " + fn; return false; }
	return true;
}

// Decodes the selected frames of an MRC / TIFF movie with RELION's image readers (as executeOwnMotionCorrection does),
// and stores them compactly: as uint8 or uint16 when that is exact (counting detectors), otherwise as float.
bool mcReadFrames(const FileName &fn, MovieSlot &slot, int first_frame_sum, int last_frame_sum, int nthreads, int read_streams)
{
	const bool in_memory = mcTiffInMemory(fn);
	size_t raw_size = 0;
	if (in_memory && !mcReadWholeFile(fn, slot.raw, raw_size, read_streams, slot.error)) return false;
	auto readImage = [&](Image<float> &img, bool readdata, long int select_img) {
		if (in_memory) img.readTiffInMemory(slot.raw.data(), raw_size, readdata, select_img);
		else img.read(fn, readdata, select_img, false, true);
	};
	Image<float> Ihead;
	readImage(Ihead, false, -1);
	slot.fnx = XSIZE(Ihead()); slot.fny = YSIZE(Ihead()); slot.fnn = NSIZE(Ihead());
	slot.frames.clear();
	for (int i = 0; i < slot.fnn; i++)
	{
		const int frame = i + 1;
		if (frame < first_frame_sum) continue;
		if (last_frame_sum > 0 && frame > last_frame_sum) continue;
		slot.frames.push_back(i);
	}
	const int n = slot.frames.size();
	const size_t npix = (size_t)slot.fnx * slot.fny;
	if (n == 0) { slot.host_type = 4; return true; }
	for (int attempt = 0; attempt < 2; attempt++)
	{
		int type = 4;
		if (attempt == 0)
		{
			Image<float> I0;
			readImage(I0, true, slot.frames[0]);
			float vmax = 0; bool integral = true;
			for (size_t k = 0; k < npix && integral; k++)
			{
				const float v = MULTIDIM_ARRAY(I0())[k];
				if (v < 0 || v != floorf(v)) integral = false;
				if (v > vmax) vmax = v;
			}
			type = !integral ? 4 : (vmax < 128 ? 1 : (vmax < 32768 ? 2 : 4));   // headroom for other frames
		}
		if (!mcEnsureSlot(slot, npix * n * type)) { slot.error = "Failed to allocate memory for " + fn; return false; }
		std::vector<int> fits(n, 1);
		std::vector<std::thread> th;
		const int nt = std::max(1, std::min(nthreads, n));
		for (int t = 0; t < nt; t++)
			th.push_back(std::thread([&, t]() {
				Image<float> img;
				for (int k = t; k < n; k += nt)
				{
					readImage(img, true, slot.frames[k]);
					const float *src = MULTIDIM_ARRAY(img());
					if (type == 4) { memcpy(slot.buf + (size_t)k * npix * 4, src, npix * 4); continue; }
					const float lim = (type == 1) ? 255.f : 65535.f;
					for (size_t q = 0; q < npix; q++)
					{
						const float v = src[q];
						if (v < 0 || v > lim || v != floorf(v)) { fits[k] = 0; break; }
						if (type == 1) slot.buf[(size_t)k * npix + q] = (unsigned char)v;
						else ((unsigned short*)slot.buf)[(size_t)k * npix + q] = (unsigned short)v;
					}
				}
			}));
		for (auto &t : th) t.join();
		bool all = true;
		for (int k = 0; k < n; k++) all = all && fits[k];
		if (all) { slot.host_type = type; return true; }
		// some frame is not representable in the compact type: read everything as float
	}
	slot.error = "Failed to read " + fn;
	return false;
}

struct WriteJob
{
	FileName fn_mic, fn_avg, fn_avg_noDW, fn_log, fn_ps, fn_star;
	bool write_dw = false, write_nodw = false, write_ps = false, ok = false;
	Image<float> Iref, Iref_noDW, PS;
	// sums as computed on the GPU; converted to images (and binned) by the writer thread
	std::vector<float> sum_dw, sum_nodw;
	int nx = 0, ny = 0;
	bool bin = false;
	RFLOAT output_angpix = 1;
	std::string log;
	std::unique_ptr<Micrograph> mic;
};

template <typename T> class BlockingQueue
{
public:
	void push(T v)
	{
		std::unique_lock<std::mutex> lk(m);
		cv_space.wait(lk, [&] { return max_size == 0 || q.size() < max_size; });
		q.push_back(std::move(v));
		cv.notify_all();
	}
	T pop()
	{
		std::unique_lock<std::mutex> lk(m);
		cv.wait(lk, [&] { return !q.empty(); });
		T v = std::move(q.front());
		q.pop_front();
		cv_space.notify_all();
		return v;
	}
	size_t max_size = 0;
private:
	std::deque<T> q;
	std::mutex m;
	std::condition_variable cv, cv_space;
};

bool mcReadFile(const FileName &fn, MovieSlot &slot, int nthreads)
{
	int fd = open(fn.c_str(), O_RDONLY);
	if (fd < 0) { slot.error = "Failed to open " + fn; return false; }
	struct stat stt;
	if (fstat(fd, &stt) != 0) { close(fd); slot.error = "Failed to stat " + fn; return false; }
	const size_t size = stt.st_size;
	if (size + 64 > slot.cap)
	{
#ifdef _CUDA_ENABLED
		if (slot.pinned) fastMCHostFree(slot.buf); else free(slot.buf);
		const size_t cap = size + size / 8 + 64;
		slot.buf = (unsigned char*)fastMCHostAlloc(cap);
		slot.pinned = slot.buf != NULL;
		if (!slot.buf) slot.buf = (unsigned char*)malloc(cap);
		slot.cap = slot.buf ? cap : 0;
#endif
		if (!slot.buf) { close(fd); slot.error = "Failed to allocate memory for " + fn; return false; }
	}
	const bool ok = mcPreadAll(fd, slot.buf, size, nthreads);
	close(fd);
	if (!ok) { slot.error = "Failed to read " + fn; return false; }
	memset(slot.buf + size, 0, 64);   // the EER decoder reads a few bytes beyond the last frame
	slot.bytes = size;
	return true;
}

} // namespace

// SLURM array (--slurm_array, src/slurm_array.h): the last task to finish its movies writes the output files
bool MotioncorrRunner::arrayTaskFinished(long int nr_done)
{
	// The markers list the movies of each task: their plots go into logfile.pdf of the last task
	std::vector<std::string> mine(fn_micrographs.begin(), fn_micrographs.end()), all;
	if (!slurm_array.taskFinished(nr_done, "movies", fn_out + "corrected_micrographs.star and logfile.pdf", mine, &all))
		return false;
	fn_micrographs = std::vector<FileName>(all.begin(), all.end());
	return true;
}

bool MotioncorrRunner::fastSupported(std::string &why)
{
#ifndef _CUDA_ENABLED
	why = "this RELION was built without CUDA";
	return false;
#else
	if (!do_own) { why = "only --use_own (RELION's own implementation) has a fast version"; return false; }
	if (fn_defect != "") { why = "a defect file is used"; return false; }
	if (even_odd_split) { why = "--even_odd_split is used"; return false; }
	if (is_tomo) { why = "tilt-series movies (tomography) are not supported yet"; return false; }
	if (mcEnvInt("RELION_FAST_MOTIONCORR", 1) == 0) { why = "RELION_FAST_MOTIONCORR=0"; return false; }
	// No usable GPU: stop instead of running the CPU code (about 100 times slower), which would rarely be wanted
	// from this binary (seen on a cluster node whose GPU was briefly unavailable at the start of a job)
	std::string cuda_error;
	if (fastMCDeviceCount(&cuda_error) < 1)
	{
		std::string msg = "relion_run_motioncorr_fast: no usable GPU was found" +
				(cuda_error.empty() ? std::string() : " (" + cuda_error + ")");
		const char *slurm_gpus = getenv("SLURM_JOB_GPUS"), *slurm_node = getenv("SLURMD_NODENAME");
		if (slurm_gpus != NULL && slurm_gpus[0] != '\0')
		{
			// SLURM gave this job a GPU that does not work: a faulty node, which then takes the next jobs too, as each
			// fails within seconds
			std::string node = (slurm_node != NULL) ? slurm_node : "this node";
			msg += " on " + node + ", although SLURM allocated GPU " + slurm_gpus + " to this job. The GPU of this node is "
				"probably faulty: tell your cluster's support, and submit again with sbatch --exclude=" + node +
				" as the queue submit command.";
		}
		else
			msg += ". Run on a node with a GPU, use relion_run_motioncorr, or set RELION_FAST_MOTIONCORR=0 to use the CPU code.";
		REPORT_ERROR(msg);
	}
	return true;
#endif
}

#ifndef _CUDA_ENABLED
void MotioncorrRunner::runFast(long int first, long int last, int rank)
{
	REPORT_ERROR("relion_run_motioncorr_fast requires CUDA");
}
#else

void MotioncorrRunner::runFast(long int first, long int last, int rank)
{
	const bool verbose = mcVerbose();
	if (pipeline_control_outputname != "")
	{
		snprintf(g_mc_failure_file, sizeof(g_mc_failure_file), "%s%s", pipeline_control_outputname.c_str(), RELION_JOB_EXIT_FAILURE);
		signal(SIGTERM, mcOnTerminate);
	}
	const int ndev = fastMCDeviceCount();
	int device = fast_local_rank % ndev;
	if (gpu_ids.length() > 0)
	{
		std::vector<std::vector<std::string> > ids;
		std::string tangled = gpu_ids;
		untangleDeviceIDs(tangled, ids);
		if (ids.size() > 0 && ids[rank % ids.size()].size() > 0)
			device = textToInteger(ids[rank % ids.size()][0]);
	}
	if (device < 0 || device >= ndev) REPORT_ERROR("relion_run_motioncorr_fast: invalid GPU id " + integerToString(device));
	FastMCEngine engine(device);

	// Several MPI ranks on one GPU: the GPU part of each movie (about a quarter of a second) is done under a
	// node-local lock per GPU, and the GPU memory is freed after each movie, so that any number of ranks fits.
	// Reading continues while a rank waits.
	const int ranks_per_gpu = (fast_local_size + ndev - 1) / ndev;
	const bool share_gpu = ranks_per_gpu > 1 && mcEnvInt("RELION_FAST_MC_GPU_LOCK", 1) != 0;
	int lock_fd = -1;
	if (share_gpu)
	{
		const std::string fn_lock = "/tmp/relion_fast_mc_" + integerToString(getuid()) + "_" + fastMCDeviceBusId(device) + ".lock";
		lock_fd = open(fn_lock.c_str(), O_RDWR | O_CREAT, 0600);
		if (lock_fd < 0) REPORT_ERROR("relion_run_motioncorr_fast: cannot create lock file " + fn_lock);
		if (rank == 0 || verbose)
			std::cout << " relion_run_motioncorr_fast: " << fast_local_size << " MPI processes share " << ndev << " GPU(s) on a node; "
			          << "they take turns on each GPU. One process per GPU (with several threads) is usually just as fast." << std::endl;
	}
	double t_lock_total = 0;
	auto gpuLock = [&]() { if (lock_fd >= 0) { const double t0 = mcNow(); while (flock(lock_fd, LOCK_EX) != 0 && errno == EINTR) {} t_lock_total += mcNow() - t0; } };
	auto gpuUnlock = [&]() { if (lock_fd >= 0) { engine.releaseMemory(); flock(lock_fd, LOCK_UN); } };

	// Network file systems give the highest throughput when several files are read at the same time,
	// each with a few streams (measured on Isilon/NFS: 8 files x 2 streams 1.2 GB/s, 1 file x 8 streams 0.4 GB/s).
	const long int nmics = last - first + 1;
	const int readers = std::max(1, std::min<int>(mcEnvInt("RELION_FAST_MC_READERS", std::max(4, std::min(8, n_threads))), nmics));
	const int read_streams = std::max(1, mcEnvInt("RELION_FAST_MC_READ_STREAMS", 2));
	const int prefetch = std::max(1, mcEnvInt("RELION_FAST_MC_PREFETCH", 2));
	if (verbose)
		std::cout << " relion_run_motioncorr_fast: rank " << rank << " uses GPU " << device << " for " << nmics << " movies; "
		          << readers << " files read at a time with " << read_streams << " streams each" << std::endl;

	// --- reader threads: each reads whole movies into free slots ---
	std::vector<MovieSlot> slots(readers + prefetch);
	BlockingQueue<MovieSlot*> free_q, ready_q;
	for (auto &s : slots) free_q.push(&s);
	std::mutex next_mutex;
	long int next_mic = first;
	std::vector<std::thread> reader_threads;
	for (int r = 0; r < readers; r++)
		reader_threads.push_back(std::thread([&]() {
			while (true)
			{
				long int imic;
				{
					std::lock_guard<std::mutex> lk(next_mutex);
					if (next_mic > last) return;
					imic = next_mic++;
				}
				MovieSlot *s = free_q.pop();
				s->imic = imic;
				s->error = "";
				s->bytes = 0;
				s->is_eer = EERRenderer::isEER(fn_micrographs[imic]);
				s->host_type = 0;
				const double t0 = mcNow();
				if (s->is_eer) mcReadFile(fn_micrographs[imic], *s, read_streams);
				else if (!CompressedMRCReader::isCompressedMRC(fn_micrographs[imic]))
					mcReadFrames(fn_micrographs[imic], *s, first_frame_sum, last_frame_sum, std::max(2, n_threads), read_streams);
				s->t_read = mcNow() - t0;
				ready_q.push(s);
			}
		}));

	// --- writer thread ---
	BlockingQueue<std::unique_ptr<WriteJob> > write_q;
	write_q.max_size = 4;
	double t_write_total = 0;
	// two writer threads: float16 conversion and writing take about a quarter of a second per movie
	const int nwriters = std::max(1, mcEnvInt("RELION_FAST_MC_WRITERS", 2));
	std::mutex write_stat_mutex;
	auto writer_fn = [&]() {
		while (true)
		{
			std::unique_ptr<WriteJob> job = write_q.pop();
			if (!job) break;
			const double t0 = mcNow();
			auto toImage = [&](std::vector<float> &sum, Image<float> &img) {
				img().resize(job->ny, job->nx);
				memcpy(MULTIDIM_ARRAY(img()), sum.data(), sum.size() * sizeof(float));
				std::vector<float>().swap(sum);
				if (job->bin) binNonSquareImage(img, bin_factor);
				img.setSamplingRateInHeader(job->output_angpix, job->output_angpix);
			};
			if (job->write_dw) toImage(job->sum_dw, job->Iref);
			if (job->write_nodw) toImage(job->sum_nodw, job->Iref_noDW);
			if (job->write_ps) job->PS.write(job->fn_ps);
			if (job->write_nodw) job->Iref_noDW.write(job->fn_avg_noDW, -1, false, WRITE_OVERWRITE, write_float16 ? Float16 : Float);
			if (job->write_dw) job->Iref.write(job->fn_avg, -1, false, WRITE_OVERWRITE, write_float16 ? Float16 : Float);
			{
				std::ofstream lf(job->fn_log);
				lf << job->log;
			}
			if (job->ok)
			{
				job->mic->write(job->fn_star);
				plotShifts(job->fn_mic, *job->mic);
			}
			std::lock_guard<std::mutex> lk(write_stat_mutex);
			t_write_total += mcNow() - t0;
		}
	};
	std::vector<std::thread> writers;
	for (int w = 0; w < nwriters; w++) writers.push_back(std::thread(writer_fn));

	// --- gain ---
	Image<float> Igain;
	int gain_kind = -1;   // 1: EER, 0: other
	auto prepareGain = [&](bool is_eer, const FileName &fn_movie) {
		if (fn_gain_reference == "" || gain_kind == (is_eer ? 1 : 0)) return;
		if (is_eer)
		{
			EERRenderer renderer;
			renderer.read(fn_movie, eer_upsampling);
			renderer.loadEERGain(fn_gain_reference, Igain());
		}
		else
			Igain.read(fn_gain_reference);
		if (!engine.setGain(MULTIDIM_ARRAY(Igain()), XSIZE(Igain()), YSIZE(Igain())))
			REPORT_ERROR("relion_run_motioncorr_fast: " + engine.last_error);
		gain_kind = is_eer ? 1 : 0;
	};

	int barstep = XMIPP_MAX(1, nmics / 60);
	slurm_array.initProgressBar(nmics, verb, rank); // (SLURM array: progress of all tasks and processes)
	double t_read_total = 0, t_gpu_total = 0, t_wait_total = 0;
	// per-stage timings (RELION_FAST_VERBOSE=1; adds GPU synchronisations)
	const char *stage_names[] = {"header", "load+decode", "gain+hotpix", "FFT", "PS", "global", "toReal", "patches", "fit", "noDW sum", "DW", "DW sum", "finish"};
	const int nstages = sizeof(stage_names) / sizeof(stage_names[0]);
	std::vector<double> stage_t(nstages, 0.);
	double stage_t0 = 0;
	auto stage = [&](int i) { if (!verbose) return; engine.sync(); const double t = mcNow(); if (i > 0) stage_t[i - 1] += t - stage_t0; stage_t0 = t; };
	const double t_start = mcNow();
	const int hotpixel_sigma = 6;
	const int fit_rmsd_threshold = 10; // px

	for (long int k = 0; k < nmics; k++)
	{
		if (k % barstep == 0 || slurm_array.active) slurm_array.progressBar(k);
		if (pipeline_control_check_abort_job())
			exit(RELION_EXIT_ABORTED);

		const double tw0 = mcNow();
		MovieSlot *slot = ready_q.pop();
		t_wait_total += mcNow() - tw0;
		t_read_total += slot->t_read;
		const long int imic = slot->imic;
		const FileName fn_mic = fn_micrographs[imic];
		if (slot->error != "") REPORT_ERROR(slot->error);

		obsModel.opticsMdt.getValue(EMDL_CTF_VOLTAGE, voltage, optics_group_micrographs[imic]-1);
		obsModel.opticsMdt.getValue(EMDL_MICROGRAPH_ORIGINAL_PIXEL_SIZE, angpix, optics_group_micrographs[imic]-1);

		const double tg0 = mcNow();
		stage(0);
		std::unique_ptr<WriteJob> job(new WriteJob());
		job->fn_mic = fn_mic;
		job->fn_avg = getOutputFileNames(fn_mic);
		job->fn_avg_noDW = job->fn_avg.withoutExtension() + "_noDW.mrc";
		job->fn_log = job->fn_avg.withoutExtension() + ".log";
		job->fn_ps = job->fn_avg.withoutExtension() + "_PS.mrc";
		job->fn_star = job->fn_avg.withoutExtension() + ".star";
		job->mic.reset(new Micrograph());
		Micrograph &mic = *job->mic;
		std::ostringstream logfile;
		logfile << "Working on " << fn_mic << " with " << n_threads << " thread(s) (relion_run_motioncorr_fast, GPU " << device << ")." << std::endl << std::endl;

		// ---- movie header ----
		const bool isEER = slot->is_eer;
		EERInfo eer;
		std::vector<unsigned char> compacted;
		bool use_compacted = false;
		int nx, ny, nn;
		Image<float> Ihead;
		CompressedMRCReader compressedMRCreader;
		const bool isCompressedMRC = !isEER && compressedMRCreader.isCompressedMRC(fn_mic);
		if (isEER)
		{
			if (!parseEER(slot->buf, slot->bytes, eer, compacted, use_compacted))
				REPORT_ERROR("relion_run_motioncorr_fast: cannot read " + fn_mic + ": " + eer.error +
				             ". Use relion_run_motioncorr for this movie.");
			const int up = eer_upsampling;
			if (!(up == 1 || up == 2 || (up == -1 && eer.width == 4096)) || (eer.subpixel_bits == 2 && up != 1 && up != 2))
				REPORT_ERROR("relion_run_motioncorr_fast: unsupported --eer_upsampling " + integerToString(up) + " for " + fn_mic);
			nx = (up == -1) ? eer.width / 2 : eer.width * up;
			ny = (up == -1) ? eer.height / 2 : eer.height * up;
			nn = eer.nframes / eer_grouping;
		}
		else if (isCompressedMRC)
		{
			compressedMRCreader.read(fn_mic, n_threads);
			nx = XSIZE(compressedMRCreader.Ihead()); ny = YSIZE(compressedMRCreader.Ihead());
			nn = NSIZE(compressedMRCreader.Ihead());
		}
		else if (slot->host_type != 0)
		{
			nx = slot->fnx; ny = slot->fny; nn = slot->fnn;
		}
		else
		{
			Ihead.read(fn_mic, false, -1, false, true);
			nx = XSIZE(Ihead()); ny = YSIZE(Ihead()); nn = NSIZE(Ihead());
		}
		mic.setMovieFromHeader(fn_mic, fn_gain_reference, bin_factor, eer_upsampling, eer_grouping, nx, ny, nn);
		// Per-movie pre-exposure of the input list (fn_micrographs may be a subset of it)
		const long int iin = (imic < (long int)process_input_index.size()) ? process_input_index[imic] : imic;
		mic.pre_exposure = pre_exposure + ((iin < (long int)pre_exposure_micrographs.size()) ? pre_exposure_micrographs[iin] : 0.);

		std::vector<int> frames;
		logfile << "Movie size: X = " << nx << " Y = " << ny << " N = " << nn << std::endl;
		logfile << "Frames to be used:";
		for (int i = 0; i < nn; i++)
		{
			int frame = i + 1;
			if (frame < first_frame_sum) continue;
			if (last_frame_sum > 0 && frame > last_frame_sum) continue;
			frames.push_back(i);
			logfile << " " << frame;
		}
		logfile << std::endl;
		const int n_frames = frames.size();
		logfile << "Frame grouping: n_frames = " << n_frames << ", requested group size = " << group << std::endl;
		const int n_groups = n_frames / group;
		if (n_groups < 3)
		{
			std::cerr << "Skipped " << fn_mic << ": too few frames (" << n_groups << " < 3) after grouping . Probably the movie is truncated or you made a mistake in frame grouping." << std::endl;
			job->log = logfile.str();
			free_q.push(slot);
			write_q.push(std::move(job));
			continue;
		}
		int n_remaining = n_frames % group;
		std::vector<int> group_start(n_groups, 0), group_size(n_groups, group);
		while (n_remaining > 0)
			for (int i = n_groups - 1; i >= 1 && n_remaining > 0; i--) { group_size[i]++; n_remaining--; }
		for (int i = 1; i < n_groups; i++) group_start[i] = group_start[i - 1] + group_size[i - 1];
		logfile << " | ";
		for (int i = 0, igroup = 0; i < n_frames; i++)
		{
			logfile << frames[i] + 1 << " ";
			if (i == group_start[igroup] + group_size[igroup] - 1) { logfile << "| "; igroup++; }
		}
		logfile << std::endl;
		if (n_frames % group != 0)
		{
			logfile << "Some groups contain more than the requested number of frames (" << group << ") because the number of frames (" << n_frames << ") was not divisible." << std::endl;
			logfile << "If you want to ignore remaining frame(s) instead, use --last_frame_sum to discard last frame(s)." << std::endl;
		}
		logfile << "interpolate_shifts = " << interpolate_shifts << std::endl << std::endl;

		// ---- frames to the GPU ----
		gpuLock();
		prepareGain(isEER, fn_mic);
		stage(1);
		bool ok = true;
		if (isEER)
		{
			FastMCEER fe;
			fe.frame_start = eer.start;
			fe.frame_size = eer.size;
			fe.width = eer.width; fe.height = eer.height;
			fe.rle_bits = eer.rle_bits; fe.subpixel_bits = eer.subpixel_bits;
			fe.upsampling = eer_upsampling;
			if (use_compacted) ok = engine.loadEER(compacted.data(), compacted.size(), fe, frames, eer_grouping);
			else ok = engine.loadEER(slot->buf, slot->bytes, fe, frames, eer_grouping);
		}
		else if (slot->host_type != 0)
		{
			if (slot->frames != frames) REPORT_ERROR("BUG: relion_run_motioncorr_fast: frame selection mismatch");
			ok = engine.loadFramesTyped(slot->buf, slot->host_type, nx, ny, n_frames);
		}
		else
		{
			std::vector<Image<float> > Iframes(n_frames);
			if (isCompressedMRC)
				for (int i = 0; i < n_frames; i++) compressedMRCreader.readFrameInto(Iframes[i], frames[i]);
			else
			{
				#pragma omp parallel for num_threads(n_threads)
				for (int i = 0; i < n_frames; i++) Iframes[i].read(fn_mic, true, frames[i], false, true);
			}
			std::vector<const float*> ptrs(n_frames);
			for (int i = 0; i < n_frames; i++) ptrs[i] = MULTIDIM_ARRAY(Iframes[i]());
			ok = engine.loadFrames(ptrs, nx, ny);
		}
		free_q.push(slot);   // the reader can refill this slot now
		if (!ok) REPORT_ERROR("relion_run_motioncorr_fast: " + engine.last_error);
		if (fn_gain_reference != "" && (XSIZE(Igain()) != nx || YSIZE(Igain()) != ny))
		{
			std::cerr << "fn_mic: " << fn_mic << " nx = " << nx << " ny = " << ny << " gain nx = " << XSIZE(Igain()) << " gain ny = " << YSIZE(Igain()) <<  std::endl;
			REPORT_ERROR("The size of the image and the size of the gain reference do not match. Make sure the gain reference has been rotated if necessary.");
		}

		stage(2);
		// ---- gain, hot pixels ----
		double mean, stddev, threshold;
		std::vector<int> hx, hy;
		if (!engine.gainAndHotPixels(fn_gain_reference != "", skip_defect, hotpixel_sigma, isEER ? 4 : 2, mean, stddev, threshold, hx, hy))
			REPORT_ERROR("relion_run_motioncorr_fast: " + engine.last_error);
		if (!skip_defect)
		{
			logfile << "In unaligned sum, Mean = " << mean << " Std = " << stddev << " Hotpixel threshold = " << threshold << std::endl;
			mic.hotpixelX = hx; mic.hotpixelY = hy;
			logfile << "Detected " << hx.size() << " hot pixels to be corrected." << std::endl;
			logfile << "Fixed hot pixels." << std::endl;
		}

		stage(3);
		// ---- FFT (and early binning) ----
		RFLOAT prescaling = 1;
		RFLOAT output_angpix = angpix * bin_factor;
		int fnx = 0, fny = 0;
		if (early_binning)
		{
			nx /= bin_factor; ny /= bin_factor;
			if (nx % 2 != 0 || ny % 2 != 0) REPORT_ERROR("The dimensions of the image after binning must be even");
			prescaling = bin_factor;
			fnx = nx; fny = ny;
			logfile << "Image size after binning: X = " << nx << " Y = " << ny << std::endl;
		}
		if (!engine.forwardFFT(fnx, fny)) REPORT_ERROR("relion_run_motioncorr_fast: " + engine.last_error);

		stage(4);
		// ---- power spectrum ----
		if (grouping_for_ps > 0)
		{
			std::vector<float> ps;
			double ps_angpix;
			if (!engine.powerSpectrum(grouping_for_ps, ps_size, (!early_binning) ? angpix : angpix * bin_factor, ps, ps_angpix))
				REPORT_ERROR("relion_run_motioncorr_fast: " + engine.last_error);
			job->PS().resize(ps_size, ps_size);
			memcpy(MULTIDIM_ARRAY(job->PS()), ps.data(), ps.size() * sizeof(float));
			job->PS.setSamplingRateInHeader(ps_angpix, ps_angpix);
			job->write_ps = true;
			logfile << "Written the power spectrum for CTF estimation: " << job->fn_ps << std::endl;
			logfile << "The pixel size for CTF estimation: " << ps_angpix << std::endl;
		}

		stage(5);
		// ---- global alignment ----
		logfile << std::endl << "Global alignment:" << std::endl;
		std::vector<double> gx, gy, grmsd;
		bool gconv;
		if (!engine.alignGlobal(bfactor / (prescaling * prescaling), ccf_downsample, max_iter, gx, gy, grmsd, gconv))
			REPORT_ERROR("relion_run_motioncorr_fast: " + engine.last_error);
		for (size_t i = 0; i < grmsd.size(); i++) logfile << " Iteration " << i + 1 << ": RMSD = " << grmsd[i] << " px" << std::endl;
		for (int i = 0; i < n_frames; i++) mic.setGlobalShift(frames[i] + 1, gx[i] * prescaling, gy[i] * prescaling);
		stage(6);
		if (!engine.toRealSpace()) REPORT_ERROR("relion_run_motioncorr_fast: " + engine.last_error);
		stage(7);

		// ---- local alignment ----
		logfile << std::endl << "Local alignments:" << std::endl;
		logfile << "Patches: X = " << patch_x << " Y = " << patch_y << std::endl;
		const bool do_local = (patch_x > 2) && (patch_y > 2);
		if (!do_local) logfile << "Too few patches to do local alignments. Local alignment is skipped." << std::endl;
		mic.model = NULL;
		if (do_local)
		{
			std::vector<FastMCPatchResult> patches;
			if (!engine.alignPatches(patch_x, patch_y, group_start, group_size, bfactor / (prescaling * prescaling), ccf_downsample, max_iter, patches))
				REPORT_ERROR("relion_run_motioncorr_fast: " + engine.last_error);
			stage(8);
			std::vector<RFLOAT> patch_xshifts, patch_yshifts, patch_frames, patch_xs, patch_ys;
			int ipatch = 1;
			for (int iy = 0; iy < patch_y; iy++)
				for (int ix = 0; ix < patch_x; ix++, ipatch++)
				{
					const FastMCPatchResult &r = patches[ipatch - 1];
					logfile << "Patch (" << iy + 1 << ", " << ix + 1 << "): " << ipatch << " / " << patch_x * patch_y;
					logfile << ", X range = [" << r.x_start << ", " << r.x_end << "), Y range = [" << r.y_start << ", " << r.y_end << ")";
					logfile << ", Center = (" << r.x_center << ", " << r.y_center << ")" << std::endl;
					for (size_t i = 0; i < r.rmsd.size(); i++) logfile << " Iteration " << i + 1 << ": RMSD = " << r.rmsd[i] << " px" << std::endl;
					if (!r.converged) continue;
					std::vector<RFLOAT> local_xshifts(r.xshifts.begin(), r.xshifts.end()), local_yshifts(r.yshifts.begin(), r.yshifts.end());
					std::vector<RFLOAT> interpolated_xshifts(n_frames), interpolated_yshifts(n_frames);
					interpolateShifts(group_start, group_size, local_xshifts, local_yshifts, n_frames, interpolated_xshifts, interpolated_yshifts);
					if (interpolate_shifts)
					{
						for (int iframe = 0; iframe < n_frames; iframe++)
						{
							interpolated_xshifts[iframe] -= interpolated_xshifts[0];
							interpolated_yshifts[iframe] -= interpolated_yshifts[0];
						}
						for (int iframe = 0; iframe < n_frames; iframe++)
						{
							patch_xshifts.push_back(interpolated_xshifts[iframe]);
							patch_yshifts.push_back(interpolated_yshifts[iframe]);
							patch_frames.push_back(iframe);
							patch_xs.push_back(r.x_center);
							patch_ys.push_back(r.y_center);
						}
					}
					else
					{
						for (int igroup = 0; igroup < n_groups; igroup++)
						{
							patch_xshifts.push_back(local_xshifts[igroup] - interpolated_xshifts[0]);
							patch_yshifts.push_back(local_yshifts[igroup] - interpolated_yshifts[0]);
							RFLOAT middle_frame = group_start[igroup] + group_size[igroup] / 2.0;
							patch_frames.push_back(middle_frame);
							patch_xs.push_back(r.x_center);
							patch_ys.push_back(r.y_center);
						}
					}
				}

			// Polynomial model, exactly as executeOwnMotionCorrection
			const int n_obs = patch_frames.size();
			const int n_params = 18;
			if (n_obs <= n_params)
			{
				std::cerr << fn_mic << ": too few valid local trajectories to fit local motion model." << std::endl;
				mic.model = NULL;
			}
			else
			{
				Matrix2D<RFLOAT> matA(n_obs, n_params);
				Matrix1D<RFLOAT> vecX(n_obs), vecY(n_obs), coeffX(n_params), coeffY(n_params);
				for (int i = 0; i < n_obs; i++)
				{
					VEC_ELEM(vecX, i) = patch_xshifts[i]; VEC_ELEM(vecY, i) = patch_yshifts[i];
					const RFLOAT x = patch_xs[i] / nx - 0.5;
					const RFLOAT y = patch_ys[i] / ny - 0.5;
					const RFLOAT z = patch_frames[i];
					const RFLOAT x2 = x * x, y2 = y * y, xy = x * y, z2 = z * z;
					const RFLOAT z3 = z2 * z;
					MAT_ELEM(matA, i, 0)  =      z;  MAT_ELEM(matA, i, 1)  =      z2; MAT_ELEM(matA, i, 2)  =      z3;
					MAT_ELEM(matA, i, 3)  = x  * z;  MAT_ELEM(matA, i, 4)  = x  * z2; MAT_ELEM(matA, i, 5)  = x  * z3;
					MAT_ELEM(matA, i, 6)  = x2 * z;  MAT_ELEM(matA, i, 7)  = x2 * z2; MAT_ELEM(matA, i, 8)  = x2 * z3;
					MAT_ELEM(matA, i, 9)  = y  * z;  MAT_ELEM(matA, i, 10) = y  * z2; MAT_ELEM(matA, i, 11) = y  * z3;
					MAT_ELEM(matA, i, 12) = y2 * z;  MAT_ELEM(matA, i, 13) = y2 * z2; MAT_ELEM(matA, i, 14) = y2 * z3;
					MAT_ELEM(matA, i, 15) = xy * z;  MAT_ELEM(matA, i, 16) = xy * z2; MAT_ELEM(matA, i, 17) = xy * z3;
				}
				const RFLOAT EPS = 1e-10;
				solve(matA, vecX, coeffX, EPS);
				solve(matA, vecY, coeffY, EPS);

				ThirdOrderPolynomialModel *model = new ThirdOrderPolynomialModel();
				model->coeffX = coeffX; model->coeffY = coeffY;
				const RFLOAT corners[4][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
				const RFLOAT dx = 1.0 / nx, dy = 1.0 / ny;
				const RFLOAT MAXIMUM_TOLERANCE = 3; // px
				RFLOAT largest_delta = 0;
				for (int z = 0; z < n_frames; z++)
				{
					RFLOAT x1, x2, x3, y1, y2, y3;
					for (int ic = 0; ic < 4; ic++)
					{
						model->getShiftAt(z, corners[ic][0], corners[ic][1], x1, y1);
						model->getShiftAt(z, corners[ic][0] + dx, corners[ic][1], x2, y2);
						model->getShiftAt(z, corners[ic][0], corners[ic][1] + dy, x3, y3);
						if (largest_delta < fabs(x2 - x1)) largest_delta = fabs(x2 - x1);
						if (largest_delta < fabs(x3 - x1)) largest_delta = fabs(x3 - x1);
						if (largest_delta < fabs(y2 - y1)) largest_delta = fabs(y2 - y1);
						if (largest_delta < fabs(y3 - y1)) largest_delta = fabs(y3 - y1);
					}
					if (largest_delta > MAXIMUM_TOLERANCE) break;
				}
				if (largest_delta > MAXIMUM_TOLERANCE)
				{
					std::cerr << fn_mic << ": could not fit a reasonable local motion model (delta > " << largest_delta << "). Global trajectory alone is used." << std::endl;
					delete model;
				}
				else
				{
					mic.model = model;
					RFLOAT rms_x = 0, rms_y = 0;
					for (int i = 0; i < n_obs; i++)
					{
						RFLOAT x_fitted, y_fitted;
						const RFLOAT x = patch_xs[i] / nx - 0.5;
						const RFLOAT y = patch_ys[i] / ny - 0.5;
						const RFLOAT z = patch_frames[i];
						model->getShiftAt(z, x, y, x_fitted, y_fitted);
						rms_x += (patch_xshifts[i] - x_fitted) * (patch_xshifts[i] - x_fitted);
						rms_y += (patch_yshifts[i] - y_fitted) * (patch_yshifts[i] - y_fitted);
						mic.patchX.push_back(patch_xs[i] * prescaling);
						mic.patchY.push_back(patch_ys[i] * prescaling);
						mic.patchZ.push_back(z + first_frame_sum); // 1-indexed
						mic.localShiftX.push_back(patch_xshifts[i] * prescaling);
						mic.localShiftY.push_back(patch_yshifts[i] * prescaling);
						mic.localFitX.push_back(x_fitted * prescaling);
						mic.localFitY.push_back(y_fitted * prescaling);
					}
					rms_x = std::sqrt(rms_x / n_obs) * prescaling; rms_y = std::sqrt(rms_y / n_obs) * prescaling;
					logfile << std::endl << "Polynomial fit RMSD: X = " << rms_x << " px Y = " << rms_y << " px" << std::endl;
					if (rms_x >= fit_rmsd_threshold || rms_y >= fit_rmsd_threshold)
					{
						logfile << "The polynomial motion model did not explain the observation very well." << std::endl;
						logfile << "Local correction is disabled for this micrograph." << std::endl;
						delete mic.model;
						mic.model = NULL;
						for (int i = 0, ilim = mic.localFitX.size(); i < ilim; i++) { mic.localFitX[i] = 0; mic.localFitY[i] = 0; }
					}
				}
			}
		}

		std::vector<double> cX, cY;
		if (mic.model != NULL)
		{
			ThirdOrderPolynomialModel *pm = (ThirdOrderPolynomialModel*)mic.model;
			for (int i = 0; i < 18; i++) { cX.push_back(pm->coeffX(i)); cY.push_back(pm->coeffY(i)); }
		}

		stage(9);
		// ---- sums ----
		std::vector<float> sum;
		job->nx = nx; job->ny = ny;
		job->bin = !early_binning && bin_factor != 1;
		job->output_angpix = output_angpix;
		if (!do_dose_weighting || save_noDW)
		{
			logfile << "Summing frames before dose weighting: ";
			if (!engine.realSpaceSum(cX, cY, sum)) REPORT_ERROR("relion_run_motioncorr_fast: " + engine.last_error);
			for (int i = 0; i < n_frames; i++) logfile << ".";
			logfile << " done" << std::endl;
			// without dose weighting, this sum is the output micrograph
			if (!do_dose_weighting) { job->sum_dw.swap(sum); job->write_dw = true; }
			else { job->sum_nodw.swap(sum); job->write_nodw = true; }
			logfile << "Written aligned but non-dose weighted sum to " << (!do_dose_weighting ? job->fn_avg : job->fn_avg_noDW) << std::endl;
		}
		if (do_dose_weighting)
		{
			if (std::abs(voltage - 300) > 2 && std::abs(voltage - 200) > 2 && std::abs(voltage - 100) > 2)
				REPORT_ERROR("Sorry, dose weighting is supported only for 300, 200 or 100 kV");
			logfile << "Pre-exposure: = " << pre_exposure << std::endl;
			std::vector<double> doses(n_frames);
			for (int iframe = 0; iframe < n_frames; iframe++)
			{
				doses[iframe] = mic.pre_exposure + dose_per_frame * (frames[iframe] + 1);
				if (std::abs(voltage - 200) <= 2) doses[iframe] /= 0.8;
				else if (std::abs(voltage - 100) <= 2) doses[iframe] /= 0.64;
			}
			stage(10);
			if (!engine.doseWeightToReal(doses, angpix * prescaling)) REPORT_ERROR("relion_run_motioncorr_fast: " + engine.last_error);
			stage(11);
			if (!engine.realSpaceSum(cX, cY, sum)) REPORT_ERROR("relion_run_motioncorr_fast: " + engine.last_error);
			stage(12);
			logfile << "Summing frames after dose weighting: ";
			for (int i = 0; i < n_frames; i++) logfile << ".";
			logfile << " done" << std::endl;
			job->sum_dw.swap(sum);
			job->write_dw = true;
			logfile << "Written aligned and dose-weighted sum to " << job->fn_avg << std::endl;
		}
		gpuUnlock();
		mic.first_frame = frames[0] + 1;

		// as saveModel()
		mic.angpix = angpix;
		mic.voltage = voltage;
		mic.dose_per_frame = dose_per_frame;
		mic.fnDefect = fn_defect;
		job->ok = true;
		job->log = logfile.str();
		t_gpu_total += mcNow() - tg0;
		if (verbose)
			std::cout << " relion_run_motioncorr_fast rank " << rank << ": " << fn_mic << " read " << slot->t_read << " s, process " << mcNow() - tg0 << " s" << std::endl;
		stage(13);
		write_q.push(std::move(job));
	}

	for (int w = 0; w < nwriters; w++) write_q.push(std::unique_ptr<WriteJob>());
	if (verbose)
	{
		std::cout << " relion_run_motioncorr_fast rank " << rank << " stage times (s/movie):";
		for (int i = 0; i < nstages; i++) std::cout << " " << stage_names[i] << "=" << stage_t[i] / std::max(1L, nmics);
		std::cout << std::endl;
	}
	for (auto &t : writers) t.join();
	for (auto &t : reader_threads) t.join();
	for (auto &s : slots)
	{
		if (s.pinned) fastMCHostFree(s.buf); else free(s.buf);
		s.buf = NULL;
	}
	engine.releaseMemory();
	slurm_array.progressBar(nmics);
	const double t_all = mcNow() - t_start;
	if (verbose || verb > 0)
		std::cout << " relion_run_motioncorr_fast rank " << rank << ": " << nmics << " movies in " << t_all << " s (" << t_all / std::max(1L, nmics)
		          << " s/movie); reading " << t_read_total << " s (waited " << t_wait_total << " s), GPU+host processing " << t_gpu_total
		          << " s, writing " << t_write_total << " s" << (lock_fd >= 0 ? ", waiting for the GPU " + floatToString(t_lock_total) + " s" : std::string("")) << std::endl;
	if (lock_fd >= 0) close(lock_fd);
}
#endif
