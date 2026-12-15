"""Faster non-maximum suppression for Topaz extract (used by relion_python_topaz_github).

Topaz spends about 95 % of `topaz extract` in topaz.algorithms.non_maximum_suppression, a python loop over all pixels
of the score map above the threshold (about 0.8 s per micrograph; the CNN on the GPU takes about 0.05 s). This module
replaces it by the same greedy algorithm compiled with numba: same sort (numpy argsort, so ties are visited in the same
order), same neighbourhood and index arithmetic (including the clipping of Topaz: suppressed indices may lie beyond
the image or wrap into the next row), same data types. The picks are identical (checked on the output files).

Nothing in the Topaz installation is changed: install() replaces the function in the loaded modules only.
RELION_TOPAZ_FAST_NMS=0 switches it off. Without numba, Topaz runs unchanged.
"""
import os
import numpy as np

try:
    import numba
except ImportError:  # pragma: no cover
    numba = None

if numba is not None:
    @numba.njit(cache=True)
    def _greedy(A, I, ii, jj, ny, nx, threshold, scores, coords):
        # S marks suppressed flat indices; Topaz clips y to [0, ny] and x to [0, nx], so indices go up to ny*nx + nx
        S = np.zeros(ny * nx + nx + 1, dtype=np.uint8)
        j = 0
        for t in range(I.shape[0]):
            i = I[t]
            if A[i] <= threshold:
                break
            if S[i] == 0:
                xx = i % nx
                yy = i // nx
                scores[j] = A[i]
                coords[j, 0] = xx
                coords[j, 1] = yy
                j += 1
                for k in range(ii.shape[0]):
                    y = yy + ii[k]
                    if y < 0:
                        y = 0
                    elif y > ny:
                        y = ny
                    x = xx + jj[k]
                    if x < 0:
                        x = 0
                    elif x > nx:
                        x = nx
                    S[y * nx + x] = 1
        return j


def non_maximum_suppression(x, r, threshold=-np.inf):
    """Same interface and results as topaz.algorithms.non_maximum_suppression (2D)."""
    width = r
    ii, jj = np.meshgrid(np.arange(-width, width + 1), np.arange(-width, width + 1))
    mask = (ii ** 2 + jj ** 2) <= r * r
    ii = np.ascontiguousarray(ii[mask], dtype=np.int64)
    jj = np.ascontiguousarray(jj[mask], dtype=np.int64)
    A = x.ravel()
    I = np.ascontiguousarray(np.argsort(A, axis=None)[::-1], dtype=np.int64)
    scores = np.zeros(len(A), dtype=np.float32)
    coords = np.zeros((len(A), 2), dtype=np.int32)
    n = _greedy(A, I, ii, jj, int(x.shape[0]), int(x.shape[1]), float(threshold), scores, coords)
    return scores[:n], coords[:n]


def install():
    if numba is None or os.environ.get('RELION_TOPAZ_FAST_NMS', '1') == '0':
        return False
    import topaz.algorithms
    import topaz.extract
    topaz.algorithms.non_maximum_suppression = non_maximum_suppression
    topaz.extract.non_maximum_suppression = non_maximum_suppression
    return True
