from __future__ import annotations

import sys

# Cap OpenBLAS/OpenMP before OpenCV/numpy spawn a thread per core.
from video_fps.rife.runtime import configure_compute_threads, lower_process_priority

configure_compute_threads()
lower_process_priority()

from video_fps.ui import main


if __name__ == "__main__":
    initial_path = sys.argv[1] if len(sys.argv) > 1 else None
    main(initial_path=initial_path)
