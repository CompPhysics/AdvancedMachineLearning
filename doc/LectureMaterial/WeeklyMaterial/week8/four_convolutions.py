"""Week 8: four ways to compute one convolution.

The 2026 lectures ended with a remark on speed: the loop over positions
is correct and slow, and there are faster routes to the same numbers.
Here the same cross-correlation of a 256 x 256 image with an F x F
filter (periodic boundary, so that all four are the same map) is
computed

  1. with loops over the output positions       (week 7, corr2d)
  2. as one matrix product on the patches       (im2col, Eq. 10.34)
  3. as two one-dimensional passes              (separable filters)
  4. as a product in Fourier space              (Eq. 10.11)

Run:  python3 four_convolutions.py      (a few seconds)
"""
import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def wrap(X, Fh, Fw):
    """Periodic padding, so that the output has the size of the input and
    output (i, j) is centred on input (i, j)."""
    return np.pad(X, ((Fh // 2, Fh // 2), (Fw // 2, Fw // 2)), mode="wrap")


def by_loops(X, W):
    Fh, Fw = W.shape
    Xp, Y = wrap(X, Fh, Fw), np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Y[i, j] = np.sum(Xp[i:i + Fh, j:j + Fw] * W)
    return Y


def by_patches(X, W):
    """All patches as rows of a matrix, times the filter as a vector.
    The windows are a view; the reshape copies every pixel F^2 times,
    which is im2col."""
    Fh, Fw = W.shape
    patches = sliding_window_view(wrap(X, Fh, Fw), (Fh, Fw))
    return patches.reshape(X.shape + (Fh * Fw,)) @ W.ravel()


def separable(X, u, v):
    """W = u v^T: filter the columns with u, then the rows with v.
    2F multiplications per pixel instead of F^2."""
    return by_patches(by_patches(X, u[:, None]), v[None, :])


def by_fft(X, W):
    """Correlation is multiplication by the conjugate in Fourier space;
    the roll puts the centre of the filter at the origin."""
    Fh, Fw = W.shape
    Wp = np.zeros_like(X)
    Wp[:Fh, :Fw] = W
    Wp = np.roll(Wp, (-(Fh // 2), -(Fw // 2)), axis=(0, 1))
    return np.fft.irfft2(np.fft.rfft2(X) * np.conj(np.fft.rfft2(Wp)),
                         s=X.shape)


def best(f, *args, repeats=5):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = f(*args)
        times.append(time.perf_counter() - t0)
    return out, 1e3 * min(times)


def main():
    rng = np.random.default_rng(8)
    X = rng.normal(size=(256, 256))
    print("=== one filter, four algorithms: 256 x 256, periodic ===")
    u, v = np.array([1.0, 2, 1]), np.array([-1.0, 0, 1])
    sobel = np.outer(u, v)
    print("  the Sobel filter is separable: (1,2,1)^T (-1,0,1) =")
    for row in sobel:
        print("     ", row)
    t0 = time.perf_counter()
    ref = by_loops(X, sobel)
    print(f"  loops over the 65536 positions: "
          f"{1e3 * (time.perf_counter() - t0):.0f} ms")
    print("  largest difference from the loops:")
    for name, Y in (("patches", by_patches(X, sobel)),
                    ("separable", separable(X, u, v)),
                    ("FFT", by_fft(X, sobel))):
        print(f"    {name:10s} {np.abs(Y - ref).max():.1e}")

    print("\n=== Gaussian filters of growing size: milliseconds ===")
    print("     F    patches  separable      FFT   difference")
    for F in (3, 5, 7, 11, 15, 31):
        g = np.exp(-0.5 * (np.arange(F) - F // 2) ** 2 / (F / 6) ** 2)
        g /= g.sum()
        W = np.outer(g, g)
        Y1, t1 = best(by_patches, X, W)
        Y2, t2 = best(separable, X, g, g)
        Y3, t3 = best(by_fft, X, W)
        diff = max(np.abs(Y2 - Y1).max(), np.abs(Y3 - Y1).max())
        print(f"    {F:2d}  {t1:9.2f}  {t2:9.2f}  {t3:7.2f}   {diff:.1e}")
    print("  (best of five runs; the time of the FFT does not depend on F)")


if __name__ == "__main__":
    main()
