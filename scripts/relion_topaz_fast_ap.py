"""Faster average precision for Topaz training (used by relion_python_topaz_github).

After every epoch, `topaz train` scores all regions of the test micrographs (about 10^8 for 100 K3 micrographs) and
calls topaz.metrics.average_precision, which sorts the (score, label) rows by viewing them as a numpy record array.
numpy sorts record arrays with a generic field-by-field comparison: 95 s of the 114 s of an epoch (H200, 500 training
micrographs; the training steps took 17 s).

The result only depends on the distinct scores in sorted order and on the number of positives at each of them:
Topaz merges equal scores into one bucket, and its float32 running count of positives is exact for 0/1 labels
(below 2^24 positives). This version sorts the scores alone (numpy's fast sort for float32), finds each positive's
bucket with searchsorted, counts the positives per bucket with bincount, and then does Topaz's arithmetic on the same
bucket arrays, so the score is identical (bit for bit). Labels other than 0/1, NaN scores or empty input use Topaz's
own function.

Nothing in the Topaz installation is changed: install() replaces the function in the loaded modules only.
RELION_TOPAZ_FAST_AP=0 switches it off.
"""
import os
import sys
import numpy as np

_original = None


def average_precision(target, pred, N=None):
    """Same interface and results as topaz.metrics.average_precision."""
    target = np.asarray(target)
    pred = np.asarray(pred)
    s = (-pred).astype(np.float32).ravel()  # as Topaz: the negated scores in float32
    t = target.ravel()
    if (s.size == 0 or s.size != t.size or np.isnan(s).any()
            or not np.all((t == 0) | (t == 1)) or np.count_nonzero(t) >= 2 ** 24):
        return _original(target, pred, N)

    n = target.sum() if N is None else N

    s_sorted = np.sort(s)
    mask = np.empty(s_sorted.size, dtype=bool)
    np.not_equal(s_sorted[:-1], s_sorted[1:], out=mask[:-1])
    mask[-1] = True  # last value is always true
    ends = np.flatnonzero(mask)        # last index of each bucket
    pp = ends + 1                      # number of predicted positives at each bucket
    values = s_sorted[ends]            # the distinct scores, ascending

    # positives per bucket (every positive's score is one of the bucket values)
    pos_bucket = np.searchsorted(values, s[t == 1], side='left')
    r = np.bincount(pos_bucket, minlength=values.size)
    tp = np.cumsum(r)                  # number of true positives at each bucket

    pr = tp / pp                       # precision at each bucket
    return np.sum(pr * r) / n          # sum_buckets precision(bucket) * hits(bucket) / n


def install():
    global _original
    if os.environ.get('RELION_TOPAZ_FAST_AP', '1') == '0':
        return False
    import topaz.metrics
    if _original is None:
        _original = topaz.metrics.average_precision
    topaz.metrics.average_precision = average_precision
    # modules that imported it by name already (later imports get the replacement from topaz.metrics)
    for name in ('topaz.training', 'topaz.extract'):
        module = sys.modules.get(name)
        if module is not None and getattr(module, 'average_precision', None) is _original:
            module.average_precision = average_precision
    return True
