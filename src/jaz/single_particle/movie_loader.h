#ifndef JAZ_MOVIE_LOADER_H
#define JAZ_MOVIE_LOADER_H

#include <src/image.h>
#include <src/jaz/image/buffered_image.h>
#include <src/renderEER.h>
#include <string>
#include <vector>
#include <thread>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

#include <omp.h>
#include <iostream>

// RELION_POLISH_TIMING=1: wall-clock times of the steps of polishing, per micrograph (on stderr)
inline bool polishTiming()
{
	static const bool on = getenv("RELION_POLISH_TIMING") != NULL && atoi(getenv("RELION_POLISH_TIMING")) != 0;
	return on;
}

class MovieLoader
{
	public:

		// TIFF movies are read whole into memory with a few large reads, and their frames are decoded from there in
		// parallel (Image::readTiffInMemory, the same decoder as for a file). Reading frame by frame from the file
		// reopens it and walks its directories for every frame (many small reads, slow on NFS), and decoded one frame
		// at a time. RELION_POLISH_TIFF_IN_MEMORY=0 reads from the file (the frames are still read in parallel).
		static bool tiffInMemory(const std::string &movieFn);
		static bool readWholeFile(const std::string &fn, std::vector<unsigned char> &buf, size_t &size, int nthreads);

		// Reads a TIFF movie into memory in the background (for the next micrograph); readDense takes it over if it is
		// the movie it loads. RELION_POLISH_PREFETCH=0: off.
		static void prefetch(const std::string &movieFn, int nthreads);
		static bool takePrefetched(const std::string &movieFn, std::vector<unsigned char> &buf, size_t &size);

		// The defective pixels in raster order (as fixDefects visits them)
		static void listDefects(const RawImage<bool>* defectivePixels, std::vector<long int> &list);

		// fixDefects on the listed pixels only; the frame mean and deviation (needed only where a defect has too few
		// valid neighbours) are computed when first needed. Same values, in the same order, as fixDefects.
		template <typename T>
		static void fixListedDefects(
				RawImage<T>& muGraphFrame,
				const RawImage<bool>* defectivePixels,
				const std::vector<long int> &list,
				bool isEER);

		// The versions with an output image reuse its buffer (when it already has the size of the movie)
		template <typename T>
		static void readDense(
				BufferedImage<T>& out,
				std::string movieFn,
				const RawImage<RFLOAT>* gainRef,
				const RawImage<bool>* defectivePixels,
				int frame0,
				int numFrames,
				RFLOAT hot,
				int num_threads);

		template <typename T>
		static void readEER(
				BufferedImage<T>& out,
				std::string movieFn,
				const RawImage<RFLOAT>* gainRef,
				const RawImage<bool>* defectivePixels,
				int frame0,
				int numFrames,
				int eer_upsampling,
				int eer_grouping,
				int num_threads);

		template <typename T>
		static BufferedImage<T> readDense(
				std::string movieFn,
				const RawImage<RFLOAT>* gainRef,
				const RawImage<bool>* defectivePixels,
				int frame0,
				int numFrames,
				RFLOAT hot,
				int num_threads);

		template <typename T>
		static BufferedImage<T> readEER(
				std::string movieFn,
				const RawImage<RFLOAT>* gainRef,
				const RawImage<bool>* defectivePixels,
				int frame0,
				int numFrames,
				int eer_upsampling,
				int eer_grouping,
				int num_threads);

		template <typename T>
		static void fixDefects(
				RawImage<T>& muGraphFrame,
				const RawImage<bool>* defectivePixels,
				int num_threads, bool isEER);
};

template <typename T>
BufferedImage<T> MovieLoader::readDense(
			std::string movieFn,
			const RawImage<RFLOAT>* gainRef,
			const RawImage<bool>* defectivePixels,
			int frame0,
			int numFrames,
			RFLOAT hot,
			int num_threads)
{
	BufferedImage<T> out;
	readDense(out, movieFn, gainRef, defectivePixels, frame0, numFrames, hot, num_threads);
	return out;
}

template <typename T>
void MovieLoader::readDense(
			BufferedImage<T>& out,
			std::string movieFn,
			const RawImage<RFLOAT>* gainRef,
			const RawImage<bool>* defectivePixels,
			int frame0,
			int numFrames,
			RFLOAT hot,
			int num_threads)
{
	const bool isCompressedMRC = CompressedMRCReader::isCompressedMRC(movieFn);

	CompressedMRCReader reader;

	const double t_start = omp_get_wtime();
	std::vector<unsigned char> raw;
	size_t raw_size = 0;
	const bool in_memory = !isCompressedMRC && tiffInMemory(movieFn) &&
		(takePrefetched(movieFn, raw, raw_size) || readWholeFile(movieFn, raw, raw_size, std::max(1, std::min(num_threads, 4))));
	const double t_read = omp_get_wtime();

	Image<float> mgStack;
	if (isCompressedMRC)
	{
		reader.read(movieFn, num_threads);
		// mgStack = bz2reader.Ihead() causes SEGV, because the array is not allocated.
		mgStack().copyShape(reader.Ihead());
	}
	else if (in_memory)
		mgStack.readTiffInMemory(raw.data(), raw_size, false, -1);
	else
		mgStack.read(movieFn, false, -1, false, true); // final true means 2D movies, not 3D map

	const std::string tag = "MovieLoader::readDense: ";

	if (mgStack.data.zdim > 1)
	{
		REPORT_ERROR_STR(tag << "the file " << movieFn << " looks like a 3D image and not a stack "
						 << "(the slices are along the Z dimension instead of N)");
	}

	const long int w0 = mgStack.data.xdim;
	const long int h0 = mgStack.data.ydim;
	const long int pixCt = w0 * h0;
	const int fc = numFrames;


	if (mgStack.data.ndim < frame0 + numFrames)
	{
		REPORT_ERROR_STR(
			tag << "insufficient number of frames in " << movieFn
			<< " (found: " << mgStack.data.ndim << ", expected: " << frame0 + numFrames << ")");
	}

	const bool useGain = gainRef != 0;
	if (useGain && (w0 != gainRef->xdim || h0 != gainRef->ydim))
	{
		REPORT_ERROR_STR(tag << "incompatible gain reference - size is different from " << movieFn);
	}

	const bool do_fixDefect = defectivePixels != 0;
	if (do_fixDefect && (w0 != defectivePixels->xdim || h0 != defectivePixels->ydim))
	{
		REPORT_ERROR_STR(tag << "incompatible defect mask - size is different from " << movieFn);
	}


	out.resize(w0, h0, fc);
	const double t_alloc = omp_get_wtime();

	std::vector<long int> defect_list;
	if (do_fixDefect) listDefects(defectivePixels, defect_list);

	if (isCompressedMRC)
	{
		for (long f = 0; f < fc; f++)
		{
			Image<float> muGraphFrame_xmipp;
			reader.readFrameInto(muGraphFrame_xmipp, frame0 + f);

			RawImage<T> muGraphFrame(muGraphFrame_xmipp);

			#pragma omp parallel for num_threads(num_threads)
			for (long int i = 0; i < pixCt; i++)
			{
				RFLOAT val = muGraphFrame[i];
				const RFLOAT gain = useGain? (*gainRef)[i] : 1;

				if (hot > 0.0 && val > hot) val = hot;

				 muGraphFrame[i] = -gain * val;
			}

			if (do_fixDefect)
			{
				fixListedDefects(muGraphFrame, defectivePixels, defect_list, false);
			}

			out.getSliceRef(f).copyFrom(muGraphFrame);
		}

		return;
	}

	// TIFF / MRC: one frame per thread, written straight into the output (with one thread, the defects are
	// filled in the same order as before)
	#pragma omp parallel num_threads(num_threads)
	{
		Image<float> muGraphFrame_xmipp;

		#pragma omp for schedule(dynamic)
		for (long f = 0; f < fc; f++)
		{
			if (in_memory)
				muGraphFrame_xmipp.readTiffInMemory(raw.data(), raw_size, true, frame0 + f);
			else
				muGraphFrame_xmipp.read(movieFn, true, frame0 + f, false, true);

			const RawImage<float> muGraphFrame(muGraphFrame_xmipp);
			RawImage<T> outFrame = out.getSliceRef(f);

			for (long int i = 0; i < pixCt; i++)
			{
				RFLOAT val = muGraphFrame[i];
				const RFLOAT gain = useGain? (*gainRef)[i] : 1;

				if (hot > 0.0 && val > hot) val = hot;

				// rounded to float as before
				outFrame[i] = (float)(-gain * val);
			}

			if (do_fixDefect)
			{
				fixListedDefects(outFrame, defectivePixels, defect_list, false);
			}
		}
	}

	if (polishTiming())
		std::cerr << "   readDense " << fc << " frames: file " << t_read - t_start << " s, header+allocation "
		          << t_alloc - t_read << " s, decode+gain+defects " << omp_get_wtime() - t_alloc << " s ("
		          << defect_list.size() << " defects)" << std::endl;
}

template <typename T>
BufferedImage<T> MovieLoader::readEER(
		std::string movieFn,
		const RawImage<RFLOAT>* gainRef,
		const RawImage<bool>* defectivePixels,
		int frame0,
		int numFrames,
		int eer_upsampling,
		int eer_grouping,
		int num_threads)
{
	BufferedImage<T> out;
	readEER(out, movieFn, gainRef, defectivePixels, frame0, numFrames, eer_upsampling, eer_grouping, num_threads);
	return out;
}

template <typename T>
void MovieLoader::readEER(
		BufferedImage<T>& out,
		std::string movieFn,
		const RawImage<RFLOAT>* gainRef,
		const RawImage<bool>* defectivePixels,
		int frame0,
		int numFrames,
		int eer_upsampling,
		int eer_grouping,
		int num_threads)
{
	EERRenderer renderer;
	renderer.read(movieFn, eer_upsampling);

	const long int w0 = renderer.getWidth();
	const long int h0 = renderer.getHeight();
	const long int pixCt = w0 * h0;
	const int fc = numFrames;
	const std::string tag = "MovieLoader::readDense: ";


	const bool useGain = gainRef != 0;
	if (useGain && (w0 != gainRef->xdim || h0 != gainRef->ydim))
	{
		REPORT_ERROR_STR(tag << "incompatible gain reference - size (x = " <<  gainRef->xdim <<
                                 ", y = " << gainRef->ydim << ") is different from " << movieFn <<
                                 " (x = " << w0 << ", y = " << h0 << ")");
	}

	const bool do_fixDefect = defectivePixels != 0;
	if (do_fixDefect && (w0 != defectivePixels->xdim || h0 != defectivePixels->ydim))
	{
		REPORT_ERROR_STR(tag << "incompatible defect mask - size (x = " << defectivePixels->xdim <<
                                 ", y = " << defectivePixels->ydim << ") is different from " << movieFn <<
                                 " (x = " << w0 << ", y = " << h0 << ")");
	}


	out.resize(w0, h0, fc);

	std::vector<long int> defect_list;
	if (do_fixDefect) listDefects(defectivePixels, defect_list);

	#pragma omp parallel for num_threads(num_threads)
	for (int f = 0; f < fc; f++)
	{
		MultidimArray<float> muGraphFrame_xmipp;
		// this takes 1-indexed frame numbers
		renderer.renderFrames(
					(frame0 + f) * eer_grouping + 1,
					(frame0 + f + 1) * eer_grouping,
					muGraphFrame_xmipp);

		RawImage<T> muGraphFrame(muGraphFrame_xmipp);

		#pragma omp parallel for num_threads(num_threads)
		for (long int i = 0; i < pixCt; i++)
		{
			const RFLOAT val = muGraphFrame[i];
			const RFLOAT gain = useGain? (*gainRef)[i] : 1.0;

			muGraphFrame[i] = -gain * val;
		}

		if (do_fixDefect)
		{
			fixListedDefects(muGraphFrame, defectivePixels, defect_list, true);
		}

		out.getSliceRef(f).copyFrom(muGraphFrame);
	}
}

template <typename T>
void MovieLoader::fixDefects(
		RawImage<T>& muGraphFrame,
		const RawImage<bool>* defectivePixels,
		int num_threads, bool isEER)
{
	const long int w0 = muGraphFrame.xdim;
	const long int h0 = muGraphFrame.ydim;
	const long int pixCt = w0 * h0;

	RFLOAT frame_mean = 0;
	long int n_valid = 0;

	#pragma omp parallel for reduction(+:frame_mean, n_valid) num_threads(num_threads)
	for (long int n = 0; n < pixCt; ++n)
	{
		if (!(*defectivePixels)[n])
		{
			frame_mean += muGraphFrame[n];
			n_valid ++;
		}
	}

	frame_mean /= n_valid;

	RFLOAT frame_var = 0;

	#pragma omp parallel for reduction(+:frame_var) num_threads(num_threads)
	for (long int n = 0; n < pixCt; ++n)
	{
		if (!(*defectivePixels)[n])
		{
			RFLOAT d = (muGraphFrame[n] - frame_mean);
			frame_var += d * d;
		}
	}

	const RFLOAT frame_std = std::sqrt(frame_var / (n_valid - 1));

	const int min_num_ok = 6;
	const int d_max = isEER ? 4: 2;
	const int PBUF_SIZE = 100;

	#pragma omp parallel for num_threads(num_threads)
	for (long int y = 0; y < h0; y++)
	for (long int x = 0; x < w0; x++)
	{
		if (!(*defectivePixels)(x,y)) continue;

		int n_ok = 0;
		RFLOAT pbuf[PBUF_SIZE];

		for (int dy = -d_max; dy <= d_max; dy++)
		for (int dx = -d_max; dx <= d_max; dx++)
		{
			const int yy = y + dy;
			const int xx = x + dx;

			if (xx < 0 || xx >= w0 || yy < 0 || yy >= h0 || (*defectivePixels)(xx,yy))
				continue;

			pbuf[n_ok] = muGraphFrame(xx,yy);
			n_ok++;
		}
//						std::cout << "n_ok = " << n_ok << std::endl;
		if (n_ok > min_num_ok)
		{
			muGraphFrame(x,y) = pbuf[rand() % n_ok];
		}
		else
		{
			muGraphFrame(x,y) = rnd_gaus(frame_mean, frame_std);
		}
	}
}

inline bool MovieLoader::tiffInMemory(const std::string &movieFn)
{
	static const bool on = (getenv("RELION_POLISH_TIFF_IN_MEMORY") == NULL || atoi(getenv("RELION_POLISH_TIFF_IN_MEMORY")) != 0);
	FileName fn(movieFn);
	FileName ext = fn.getFileFormat();
	if (ext == "gain") ext = "tif";   // as fImageHandler::openFile
	// plain file names only (no "n@stack", "file:tif" or "%" forms)
	return on && ext.contains("tif") && fn == fn.removeFileFormat() && fn.find_first_of("@%") == std::string::npos;
}

inline bool MovieLoader::readWholeFile(const std::string &fn, std::vector<unsigned char> &buf, size_t &size, int nthreads)
{
	int fd = open(fn.c_str(), O_RDONLY);
	if (fd < 0) return false;
	struct stat stt;
	if (fstat(fd, &stt) != 0) { close(fd); return false; }
	size = stt.st_size;
	buf.resize(size + 1);
	nthreads = std::max(1, std::min<int>(nthreads, (int)(size / (8 << 20)) + 1));
	std::vector<std::thread> th;
	std::vector<int> ok(nthreads, 1);
	for (int t = 0; t < nthreads; t++)
		th.push_back(std::thread([&, t]() {
			size_t a = size * t / nthreads, b = size * (t + 1) / nthreads;
			while (a < b)
			{
				ssize_t r = pread(fd, buf.data() + a, std::min<size_t>(b - a, 16 << 20), a);
				if (r <= 0) { ok[t] = 0; return; }
				a += r;
			}
		}));
	for (auto &t : th) t.join();
	close(fd);
	for (int t = 0; t < nthreads; t++)
		if (!ok[t]) return false;
	return true;
}

struct MovieLoaderPrefetch
{
	std::string fn;
	std::vector<unsigned char> buf;
	size_t size = 0;
	bool ok = false;
	std::thread th;

	~MovieLoaderPrefetch() { if (th.joinable()) th.join(); }
};

inline MovieLoaderPrefetch &movieLoaderPrefetchSlot()
{
	static MovieLoaderPrefetch slot;
	return slot;
}

inline void MovieLoader::prefetch(const std::string &movieFn, int nthreads)
{
	static const bool on = (getenv("RELION_POLISH_PREFETCH") == NULL || atoi(getenv("RELION_POLISH_PREFETCH")) != 0);
	if (!on || !tiffInMemory(movieFn)) return;
	MovieLoaderPrefetch &slot = movieLoaderPrefetchSlot();
	if (slot.th.joinable()) slot.th.join();
	if (slot.fn == movieFn && slot.ok) return;
	slot.fn = movieFn;
	slot.ok = false;
	slot.th = std::thread([&slot, movieFn, nthreads]() {
		slot.ok = readWholeFile(movieFn, slot.buf, slot.size, nthreads);
	});
}

inline bool MovieLoader::takePrefetched(const std::string &movieFn, std::vector<unsigned char> &buf, size_t &size)
{
	MovieLoaderPrefetch &slot = movieLoaderPrefetchSlot();
	if (slot.fn != movieFn) return false;
	if (slot.th.joinable()) slot.th.join();
	const bool ok = slot.ok;
	if (ok)
	{
		buf.swap(slot.buf);
		size = slot.size;
	}
	slot.fn = "";
	slot.ok = false;
	return ok;
}

inline void MovieLoader::listDefects(const RawImage<bool>* defectivePixels, std::vector<long int> &list)
{
	list.clear();
	const long int pixCt = defectivePixels->xdim * defectivePixels->ydim;
	for (long int n = 0; n < pixCt; n++)
		if ((*defectivePixels)[n]) list.push_back(n);
}

template <typename T>
void MovieLoader::fixListedDefects(
		RawImage<T>& muGraphFrame,
		const RawImage<bool>* defectivePixels,
		const std::vector<long int> &list,
		bool isEER)
{
	const long int w0 = muGraphFrame.xdim;
	const long int h0 = muGraphFrame.ydim;
	const long int pixCt = w0 * h0;

	bool have_stats = false;
	RFLOAT frame_mean = 0, frame_std = 0;

	const int min_num_ok = 6;
	const int d_max = isEER ? 4: 2;
	const int PBUF_SIZE = 100;

	for (size_t k = 0; k < list.size(); k++)
	{
		const long int y = list[k] / w0;
		const long int x = list[k] % w0;

		int n_ok = 0;
		RFLOAT pbuf[PBUF_SIZE];

		for (int dy = -d_max; dy <= d_max; dy++)
		for (int dx = -d_max; dx <= d_max; dx++)
		{
			const int yy = y + dy;
			const int xx = x + dx;

			if (xx < 0 || xx >= w0 || yy < 0 || yy >= h0 || (*defectivePixels)(xx,yy))
				continue;

			pbuf[n_ok] = muGraphFrame(xx,yy);
			n_ok++;
		}

		if (n_ok > min_num_ok)
		{
			muGraphFrame(x,y) = pbuf[rand() % n_ok];
		}
		else
		{
			if (!have_stats)
			{
				// as fixDefects: over the valid pixels, before any defect is filled (defects are never valid)
				long int n_valid = 0;
				for (long int n = 0; n < pixCt; ++n)
					if (!(*defectivePixels)[n]) { frame_mean += muGraphFrame[n]; n_valid++; }
				frame_mean /= n_valid;
				RFLOAT frame_var = 0;
				for (long int n = 0; n < pixCt; ++n)
					if (!(*defectivePixels)[n]) { RFLOAT d = (muGraphFrame[n] - frame_mean); frame_var += d * d; }
				frame_std = std::sqrt(frame_var / (n_valid - 1));
				have_stats = true;
			}
			muGraphFrame(x,y) = rnd_gaus(frame_mean, frame_std);
		}
	}
}

#endif
