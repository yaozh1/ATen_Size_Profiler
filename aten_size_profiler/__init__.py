__version__ = "0.2.2"

import sys as _sys
from pathlib import PurePath as _PurePath

from .collector import (
    AtenCollector,
    CallRecord,
    OperatorAggregate,
    TensorInfo,
    collect_input_tensors,
)
from .config import ProfilerConfig, load_config
from .distributed import RankInfo, get_rank_info, ranked_output_path
from .dispatch_mode import AtenSizeMode
from .exporter import export_collector
from .runtime import (
    get_collector,
    get_iteration_status,
    get_status,
    is_installed,
    is_recording,
    pause_profiler,
    resume_profiler,
    start_profiler,
    stop_profiler,
)

# Commands of this package read a trace that a previous run left behind.
# Importing the package is what starts the profiler, and a started profiler
# opens the same trace path when it exits, which would rewrite the crash site
# as an empty run. These commands therefore never auto-start.
_TOOL_MODULES = frozenset({"crash_convert", "crash_repro"})


def _runs_tool_module() -> bool:
    program = _sys.argv[0] if _sys.argv else ""
    if program and _PurePath(program).stem in _TOOL_MODULES:
        return True
    original = getattr(_sys, "orig_argv", ())
    return (
        len(original) >= 3
        and original[1] == "-m"
        and original[2]
        in {f"aten_size_profiler.{name}" for name in _TOOL_MODULES}
    )


_AUTO_MODE = None if _runs_tool_module() else start_profiler()

__all__ = [
    "AtenCollector",
    "AtenSizeMode",
    "CallRecord",
    "OperatorAggregate",
    "ProfilerConfig",
    "RankInfo",
    "TensorInfo",
    "collect_input_tensors",
    "export_collector",
    "__version__",
    "get_collector",
    "get_iteration_status",
    "get_rank_info",
    "get_status",
    "is_installed",
    "is_recording",
    "load_config",
    "pause_profiler",
    "resume_profiler",
    "ranked_output_path",
    "start_profiler",
    "stop_profiler",
]
