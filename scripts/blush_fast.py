"""Faster Blush regularisation for 3D classification and refinement (used by relion_refine_fast through
relion_python_blush).

Runs the installed relion_blush package (same model, same maths) with faster preparation of its input:
- the reconstructions from RELION's padded Fourier data are computed from the part within the current resolution
  only (read memory-mapped), with an inverse FFT of only the lines that contain data and only the real-space part
  that is kept (the same transform, in double precision as numpy); classification does not compute the unfiltered
  reconstruction, which it does not use (relion_blush computes it and discards it);
- they are computed while loading, i.e. before relion_blush waits for its GPU lock, so that the RELION processes that
  run Blush at the same time (classes, or the two half maps) do not queue for the GPU while doing CPU work;
- the 3D FFTs of the pre- and post-processing are multithreaded (torch), in double precision as numpy does them;
- the per-class start delay of relion_blush (0.2 s x class number, to stagger processes that start together) is
  skipped: the GPU lock file already serialises them;
- the radial masks are computed once per process (RELION_FAST_BLUSH_SERVER).
The reconstructions agree with relion_blush to the last bits (FFT round-off), the output maps to float32 precision.
RELION_FAST_BLUSH_REFINE=0: refinement (half maps and final map) runs relion_blush unchanged.

With RELION_FAST_BLUSH_SERVER=1 (set by relion_refine_fast), one process serves all Blush calls of a RELION process,
so that python, torch and the model are loaded once instead of once per class (3-4 s each): each line on standard
input holds the arguments of one relion_python_blush call; what relion_blush prints for it (normally "success") is
written to file descriptor 3, followed by a line END_MARK. The process ends at the end of its input.

Environment: RELION_FAST_BLUSH_THREADS (default: the CPUs this process may use), RELION_FAST_BLUSH=0 (off, in the
relion_python_blush wrapper).
"""
import os
import re
import sys
import time


def _nthreads():
    e = os.environ.get("RELION_FAST_BLUSH_THREADS")
    if e:
        try:
            return max(1, int(e))
        except ValueError:
            pass
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def install():
    import numpy as np
    import torch
    from relion_blush import command_line as cl
    from relion_blush import util

    torch.set_num_threads(_nthreads())
    original_load = cl.load_input_data
    original_get_reconstructions = cl.get_reconstructions
    original_fft = cl.fft
    original_ifft = cl.ifft
    original_radial_mask = cl.radial_mask_
    state = {"fast": False}  # (RELION_FAST_BLUSH_REFINE=0: refinement keeps relion_blush's own functions)

    def fft(grid):
        # = np.fft.rfftn(np.fft.fftshift(grid)).astype(np.complex64) (numpy computes in double precision)
        if not state["fast"]:
            return original_fft(grid)
        t = torch.from_numpy(np.ascontiguousarray(grid)).to(torch.float64)
        return torch.fft.rfftn(torch.fft.fftshift(t)).to(torch.complex64).numpy()

    def ifft(grid_ft):
        # = np.fft.ifftshift(np.fft.irfftn(grid_ft)).astype(np.float32)
        if not state["fast"]:
            return original_ifft(grid_ft)
        t = torch.from_numpy(np.ascontiguousarray(grid_ft)).to(torch.complex128)
        s = (t.shape[0], t.shape[1], 2 * (t.shape[2] - 1))
        return torch.fft.ifftshift(torch.fft.irfftn(t, s=s)).to(torch.float32).numpy()

    def interp(x, xp, fp):
        # np.interp(x, xp, fp) for increasing xp (same formula, including numpy's nan fallback); element-wise, in
        # slabs of x to limit the memory of the temporaries
        if x.dim() > 1 and x.numel() > (1 << 24):
            step = max(1, (1 << 24) // max(1, x[0].numel()))
            return torch.cat([interp_(x[i:i + step], xp, fp) for i in range(0, x.shape[0], step)])
        return interp_(x, xp, fp)

    def interp_(x, xp, fp):
        n = xp.shape[0]
        j = torch.clamp(torch.searchsorted(xp, x, right=True) - 1, 0, n - 2)
        x0, x1, y0, y1 = xp[j], xp[j + 1], fp[j], fp[j + 1]
        slope = (y1 - y0) / (x1 - x0)
        r = slope * (x - x0) + y0
        bad = torch.isnan(r)
        if bool(bad.any()):
            r2 = slope * (x - x1) + y1
            r = torch.where(bad, r2, r)
            r = torch.where(torch.isnan(r) & (y0 == y1), y0, r)
        r = torch.where(x >= xp[n - 1], fp[n - 1], r)
        r = torch.where(x < xp[0], fp[0], r)
        return r

    def sparse_pad_ifft(d, F, shape, kz, ky, nx):
        # = pad_ifft(G.astype(np.complex64), d) of relion_blush, where G (Fourier grid of the given shape) is F at the
        # frequencies kz x ky x [0, nx) and zero elsewhere: the inverse FFT is done as three 1D passes over the lines
        # that contain data, and only for the central part of the real-space box that is kept (same transform)
        Z, Y, X = shape
        N = 2 * (X - 1)  # real-space size of the padded box (= Z = Y)
        # Real-space output: centre (ifftshift) and crop to out_sz, i.e. source indices (i + N/2) % N, i in [f, t)
        in_sz = N
        if d["padding"] > 1:
            out_sz = round(in_sz / d["padding"])
            out_sz += out_sz % 2
        else:
            out_sz = in_sz
        f = in_sz // 2 - out_sz // 2
        keep = torch.from_numpy((np.arange(f, f + out_sz) + N // 2) % N)
        # z: inverse DFT of length Z for the data lines, keep the output rows (in slabs of y, to save memory)
        H = torch.zeros((out_sz, Y, nx), dtype=torch.complex128)
        kzt = torch.from_numpy(kz)
        step = max(1, int((256 << 20) // (16 * Z * nx)))
        for y0 in range(0, len(ky), step):
            y1 = min(len(ky), y0 + step)
            G = torch.zeros((Z, y1 - y0, nx), dtype=torch.complex128)
            G[kzt] = F[:, y0:y1].to(torch.complex128)  # (F: complex64, as relion_blush's input to the inverse FFT)
            H[:, torch.from_numpy(ky[y0:y1])] = torch.fft.ifft(G, dim=0).index_select(0, keep)
            del G
        # y
        H = torch.fft.ifft(H, dim=1).index_select(1, keep)
        # x: complex-to-real
        Hx = torch.zeros((out_sz, out_sz, X), dtype=torch.complex128)
        Hx[:, :, :nx] = H
        del H
        grid = torch.fft.irfft(Hx, n=N, dim=2).index_select(2, keep).to(torch.float32)
        del Hx
        grid = np.ascontiguousarray(grid.numpy())
        return util.gridding_correct(grid, d["padding"], original_size=d["original_size"])

    def fast_reconstructions(d, real, imag, kernel, tau2_spectra, unfiltered):
        # = get_reconstructions(d) of relion_blush: (unfiltered reconstruction or None, Wiener-filtered reconstruction).
        # Only the voxels within max_r (the current resolution) are non-zero, so everything is computed from the box
        # of frequencies -rb..rb (read from the memory-mapped files).
        Z, Y, X = kernel.shape
        if tau2_spectra is None:  # relion_blush would fail here (reg_grid None); keep its behaviour
            raise TypeError("unsupported operand type(s) for +: 'float' and 'NoneType'")
        rb = min(int(np.ceil(d["max_r"])), Z // 2 - 1, X - 1)
        kz = np.r_[0:rb + 1, Z - rb:Z]  # FFT-ordered indices of the frequencies -rb..rb
        ky = np.r_[0:rb + 1, Y - rb:Y]
        nx = rb + 1
        coord = lambda n, k: torch.from_numpy(np.where(k < n // 2, k, k - n).astype(np.float64))
        zs, ys = coord(Z, kz), coord(Y, ky)
        xs = torch.arange(nx, dtype=torch.float64)
        sub = lambda a: torch.from_numpy(np.ascontiguousarray(a[kz][:, ky, :nx]))
        R = torch.sqrt(xs[None, None, :] ** 2 + ys[None, :, None] ** 2 + zs[:, None, None] ** 2)
        mask = (R < d["max_r"]).to(torch.float64)
        scale = (Z / d["padding"]) ** 2
        unweighted = torch.complex(sub(real).to(torch.float64), sub(imag).to(torch.float64))
        unweighted.mul_(mask * scale)
        del mask
        kern = sub(kernel)
        recons_unfil = None
        if unfiltered:
            # weight margin: 0.001 x the average of the kernel over the Fourier shell floor(R) of each voxel
            # (grid_spectral_average_torch over the whole grid; the shells of the voxels within max_r, R < ceil(max_r),
            # lie within the box, whose voxels are in the same order as in the whole grid: same single-precision sums)
            shell = R.long()
            nsh = int(shell.max()) + 1
            sums = torch.zeros(nsh).scatter_add_(0, shell.flatten(), kern.flatten())
            counts = torch.zeros(nsh).scatter_add_(0, shell.flatten(), torch.ones(shell.numel()))
            margin = ((sums / counts) * 0.001)[shell]
            del shell
            denominator = (kern + margin) + 1e-30  # single precision, as relion_blush
            del margin
            F = (unweighted / denominator.to(torch.float64)).to(torch.complex64)
            del denominator
            recons_unfil = sparse_pad_ifft(d, F, (Z, Y, X), kz, ky, nx).astype(float)
            del F
        idx = torch.from_numpy(d["spectral1d_index"] * d["padding"]).to(torch.float64)
        val = torch.from_numpy(1. / (tau2_spectra * d["fudge"] * d["padding"] ** 3 + 1e-20)).to(torch.float64)
        denominator = kern.to(torch.float64) + interp(R, idx, val) + 1e-30
        del R, kern
        F = (unweighted / denominator).to(torch.complex64)
        del unweighted, denominator
        recons = sparse_pad_ifft(d, F, (Z, Y, X), kz, ky, nx).astype(float)
        return recons_unfil, recons

    def load_input_data(star_file_path):
        state["fast"] = False
        star = util.load_star(star_file_path)
        general = star['external_reconstruct_general']
        tau = star['external_reconstruct_tau2']
        if os.environ.get("RELION_FAST_BLUSH_REFINE") == "0":
            fsc = np.array(tau['rlnGoldStandardFsc'], dtype=float)
            if "half1" in star_file_path or "half2" in star_file_path or np.any(fsc != 0):
                return original_load(star_file_path)  # refinement: relion_blush unchanged

        t0 = time.time()
        d = {}
        # relion_blush: class number, only used for a start delay of 0.2 s per class in classification
        d["volume_id"] = 1
        class_id = re.search("class([0-9]{3})", star_file_path)
        if class_id:
            d["volume_id"] = max(int(class_id.group(1)), 0)
        else:
            body_id = re.search("body([0-9]{3})", star_file_path)
            if body_id:
                d["volume_id"] = max(int(body_id.group(1)), 0)
        d["job_dir"] = os.path.dirname(os.path.realpath(general['rlnExtReconsResult']))
        d["log_path"] = general['rlnExtReconsResult'][:-4] + ".log"
        d["fudge"] = float(general['rlnTau2FudgeFactor'])
        import mrcfile
        # memory-mapped: only the part within the current resolution is read
        mrcs = [mrcfile.mmap(general[k], mode='r') for k in ('rlnExtReconsDataReal', 'rlnExtReconsDataImag', 'rlnExtReconsWeight')]
        real, imag, kernel = [m.data for m in mrcs]
        d["shape"] = kernel.shape
        d["original_size"] = int(general['rlnOriginalImageSize'])
        d["padding"] = float(general['rlnPaddingFactor'])
        d["current_size"] = int(general['rlnCurrentImageSize'])
        d["max_r"] = d["current_size"] * d["padding"] / 2
        d["particle_diameter"] = float(general['rlnParticleDiameter'])
        d["output_path"] = general['rlnExtReconsResult']
        d["pixel_size"] = float(general['rlnPixelSize'])
        d["spectral1d_index"] = np.array(tau['rlnSpectralIndex'], dtype=float)
        tau2_spectra = np.array(tau['rlnReferenceTau2'], dtype=float)
        if np.any(tau2_spectra != 0):
            d["tau2_spectra"] = tau2_spectra
        else:
            tau2_spectra = None
        fsc_spectra = np.array(tau['rlnGoldStandardFsc'], dtype=float)
        if np.any(fsc_spectra != 0):
            d["fsc_spectra"] = fsc_spectra
        d["fsc_grid"] = None  # (not used by relion_blush)
        if "half1" in star_file_path:
            d["doing_half_maps"], d["this_half_index"], d["other_half_index"] = True, 1, 2
        elif "half2" in star_file_path:
            d["doing_half_maps"], d["this_half_index"], d["other_half_index"] = True, 2, 1
        else:
            d["doing_half_maps"], d["this_half_index"], d["other_half_index"] = False, None, None
        if d["doing_half_maps"]:
            d["mode"] = "refine"
        elif "fsc_spectra" in d:
            d["mode"] = "refine_final"
        else:
            d["mode"] = "classification"
            d["volume_id"] = 0  # skip the start delay: the GPU lock file already serialises the processes
        t1 = time.time()
        # classification does not use the unfiltered reconstruction (relion_blush computes it and discards it)
        d["_fast_recons"] = fast_reconstructions(d, real, imag, kernel, tau2_spectra, unfiltered=(d["mode"] != "classification"))
        for m in mrcs:
            m.close()
        d["_fast_times"] = (t1 - t0, time.time() - t1)
        state["fast"] = True
        return d

    def get_reconstructions(data):
        if "_fast_recons" in data:
            cl.logger.info(f"relion_refine_fast Blush: load {data['_fast_times'][0]:.2f} s, reconstruction "
                           f"{data['_fast_times'][1]:.2f} s ({torch.get_num_threads()} threads)")
            return data.pop("_fast_recons")
        return original_get_reconstructions(data)

    radial_masks = {}

    def radial_mask_(pixel_size, particle_diameter, size):
        # the same masks in every call of a persistent process (RELION_FAST_BLUSH_SERVER): computed once
        if not state["fast"]:
            return original_radial_mask(pixel_size=pixel_size, particle_diameter=particle_diameter, size=size)
        key = (float(pixel_size), float(particle_diameter), int(size))
        if key not in radial_masks:
            if len(radial_masks) >= 4:
                radial_masks.clear()
            radial_masks[key] = original_radial_mask(pixel_size=pixel_size, particle_diameter=particle_diameter, size=size)
        return radial_masks[key].clone()

    cl.load_input_data = load_input_data
    cl.get_reconstructions = get_reconstructions
    cl.radial_mask_ = radial_mask_
    cl.fft = fft
    cl.ifft = ifft
    return True


END_MARK = "__relion_fast_blush_end__"


def serve():
    import contextlib
    import io
    import shlex
    import traceback
    install()
    import torch
    from relion_blush import main as blush_main
    from relion_blush import command_line as cl
    out = os.fdopen(3, "w")
    # relion_blush calls exit() on errors, which also closes sys.stdin: read the requests from a copy of it
    requests = os.fdopen(os.dup(0), "r")
    sys.stdin = open(os.devnull)
    for line in requests:
        if sys.stdin.closed:
            sys.stdin = open(os.devnull)
        args = shlex.split(line)
        if not args:
            continue
        buf = io.StringIO()
        sys.argv = ["relion_python_blush"] + args
        try:
            with contextlib.redirect_stdout(buf):
                blush_main()
        except SystemExit:
            pass
        except BaseException:
            buf.write(traceback.format_exc())
        try:
            cl.logger.complete()  # write the queued log messages of this call
        except Exception:
            pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        out.write(buf.getvalue().rstrip("\n") + "\n" + END_MARK + "\n")
        out.flush()
    try:
        cl.logger.remove()
    except Exception:
        pass
    return 0


def main():
    if os.environ.get("RELION_FAST_BLUSH_SERVER") == "1":
        return serve()
    install()
    from relion_blush import main as blush_main
    return blush_main()


if __name__ == "__main__":
    sys.exit(main())
