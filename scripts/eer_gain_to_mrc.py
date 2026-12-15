#!/usr/bin/env python3
"""
Convert a Thermo EER .gain TIFF file into an .mrc gain reference that
works with RELION's motioncorr under DEFAULT flags (no --gain_flip, no
--gain_rotation).

Background
----------
A Thermo .gain file is a TIFF storing the multiplicative gain (already
1/response, ready to multiply). RELION's motioncorr with default flags
reads a .mrc gain file and auto-inverts it (loadEERGain, is_multiplicative
== False), then multiplies movies by the result. To end up with the
correctly Y-flipped multiplicative gain after RELION's auto-inversion,
the written .mrc must contain flipud(1/D) where D is the raw .gain
pixel array.

Final gain applied to each EER movie pixel (i,j):
    Igain[i][j] = mean(M)/M[i][j], where M = flipud(1/D)
                = mean(1/D) * flipud(D)[i][j]
(proportional to the Y-flipped multiplicative gain, as desired.)

Usage
-----
    python eer_gain_to_mrc.py input.gain output.mrc
    python eer_gain_to_mrc.py input.gain output.mrc --no-flip
    python eer_gain_to_mrc.py input.gain output.mrc --no-invert

Then pass output.mrc as the gain reference in the RELION motioncorr
job with no --gain_flip or --gain_rotation set.
"""
import argparse
import sys

import numpy as np
import tifffile
import mrcfile


def convert(input_path: str, output_path: str, flip_y: bool, invert: bool) -> None:
    with tifffile.TiffFile(input_path) as tif:
        gain = tif.asarray()

    print(f"Read {input_path}: shape={gain.shape}, dtype={gain.dtype}")
    print(f"  min={gain.min():.4g}, max={gain.max():.4g}, "
          f"mean={gain.mean():.4g}, zeros={np.count_nonzero(gain == 0)}")

    out = gain.astype(np.float32)

    if invert:
        inv = np.zeros_like(out)
        nonzero = out != 0
        inv[nonzero] = 1.0 / out[nonzero]
        out = inv
        print("  inverted pixels (0 -> 0 preserved as defect)")

    if flip_y:
        out = np.flipud(out)
        print("  applied Y flip")

    with mrcfile.new(output_path, overwrite=True) as mrc:
        mrc.set_data(out)
        mrc.update_header_from_data()

    print(f"Wrote {output_path}: shape={out.shape}")
    print("In RELION motioncorr: use this file as the gain reference, "
          "leave 'Flip gain reference' at 'No flipping' and rotation at 0.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", help="Input .gain file (TIFF format)")
    parser.add_argument("output", help="Output .mrc file")
    parser.add_argument(
        "--no-flip",
        action="store_true",
        help="Skip the Y flip (use if your gain does not need flipping).",
    )
    parser.add_argument(
        "--no-invert",
        action="store_true",
        help="Skip the pixel inversion (use only if the source is already "
             "non-multiplicative / response-form).",
    )
    args = parser.parse_args()

    convert(
        args.input,
        args.output,
        flip_y=not args.no_flip,
        invert=not args.no_invert,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
