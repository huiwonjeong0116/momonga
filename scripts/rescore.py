"""Score existing prediction arrays against the original ground truth on CPU."""

import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "submission")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

if __name__ == "__main__":
    from methods.analysis.rescore import main

    main()
