# Source from the repository root.
export EDMORE="$PWD/data/vendor/EDMORE"
export LD_LIBRARY_PATH="$PWD/data/runtime/usr/lib/$(uname -m)-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMBA_NUM_THREADS=4
