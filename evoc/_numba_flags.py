"""Shared numba compilation flags."""

# fastmath without the ``nnan`` and ``ninf`` flags. With those flags LLVM may
# assume no value is ever NaN or infinite and fold away explicit checks such
# as ``x == np.inf`` or ``np.isfinite(x)`` (LLVM 20+, numba >= 0.62, does so),
# which silently breaks kernels that use infinity as a sentinel or must handle
# missing neighbours. Kernels that compare against inf or NaN should use these
# flags rather than ``fastmath=True``.
FASTMATH_FLAGS = {"nsz", "arcp", "contract", "afn", "reassoc"}
