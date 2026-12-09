"""Convert a crash trace (``.jsonl``) to an Excel report after the fact.

``aten_size_profiler`` writes one trace file per rank next to the configured
Excel path. When the process dies inside an operator the trace is never
finished, so this module rebuilds the report from what reached the disk: it
keeps the calls that completed (``"done   "``), skips the one that was still
running (the crash site), and records the crash site in the metadata.

Not every failure kills the process. Some faults surface as a normal Python
exception instead (``torch.AcceleratorError`` on CUDA for an assert-checked
kernel, for example): the operator's record is marked ``"raised "`` rather
than staying ``"running"``, and the process can keep running afterwards. The
exported metadata records that operator too (``raised_op`` and friends), and
``trace_status`` becomes ``"raised"`` rather than ``"complete"`` so the
report does not look clean when an operator actually failed.

Usage::

    python -m aten_size_profiler.crash_convert trace.jsonl [report.xlsx]

The report is written next to the trace as ``<trace>.xlsx`` when no output
path is given. ``parse_trace`` returns the same information as a plain dict
for scripts that want the raw data.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .collector import AtenCollector, TensorInfo
from .config import validate_output_path
from .exporter import export_collector


def _parse_call(record: dict[str, Any]) -> dict[str, Any]:
    """Normalise one call record; tolerate missing optional fields."""
    inputs = []
    for item in record.get("inputs") or ():
        if not isinstance(item, dict):
            continue
        inputs.append(
            dict(
                path=str(item.get("path", "")),
                shape=tuple(int(v) for v in item.get("shape") or ()),
                dtype=str(item.get("dtype", "")),
                device=str(item.get("device", "")),
                stride=(
                    None
                    if item.get("stride") is None
                    else tuple(int(v) for v in item["stride"])
                ),
                numel=int(item.get("numel", 0)),
                element_size=int(item.get("element_size", 0)),
                storage_offset=(
                    None
                    if item.get("storage_offset") is None
                    else int(item["storage_offset"])
                ),
            )
        )
    scalars = tuple(
        (str(pair[0]), str(pair[1]))
        for pair in record.get("scalars") or ()
        if isinstance(pair, (list, tuple)) and len(pair) == 2
    )
    return {
        "seq": int(record.get("seq", 0)),
        "op": str(record.get("op", "")),
        "inputs": tuple(inputs),
        "scalars": scalars,
        "iteration": record.get("iteration"),
        "rank": record.get("rank", 0),
        "thread": record.get("thread"),
        "synced": bool(record.get("synced", False)),
        "status": str(record.get("status", "")),
    }


def parse_trace(path: str | Path) -> dict[str, Any]:
    """Parse a crash trace file.

    Returns ``header``, ``calls`` (completed calls in trace order),
    ``crashed_call`` (the last record still marked ``running``; None when the
    trace ended cleanly), ``last_raised_call`` (the most recent record marked
    ``raised``, i.e. the operator a Python exception propagated out of; None
    when no call ever raised), ``end`` (the end marker; None when the process
    was killed before shutting down) and ``counts``.
    """
    trace_path = Path(path)
    header: dict[str, Any] | None = None
    end: dict[str, Any] | None = None
    calls: list[dict[str, Any]] = []
    running: dict[str, Any] | None = None
    last_raised: dict[str, Any] | None = None
    raised = 0
    malformed = 0
    call_records = 0
    with trace_path.open("rb") as stream:
        for raw in stream:
            # A killed process can leave a torn last line; it is ignored.
            if not raw.endswith(b"\n"):
                malformed += 1
                continue
            try:
                record = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                malformed += 1
                continue
            if not isinstance(record, dict):
                malformed += 1
                continue
            kind = record.get("kind")
            if kind == "header":
                header = record
            elif kind == "end":
                end = record
            elif kind == "call":
                call_records += 1
                status = str(record.get("status", "")).strip()
                if status == "done":
                    calls.append(_parse_call(record))
                    running = None
                elif status == "running":
                    running = _parse_call(record)
                elif status == "raised":
                    raised += 1
                    last_raised = _parse_call(record)
                    running = None
                else:
                    malformed += 1
            else:
                malformed += 1
    return {
        "header": header,
        "calls": calls,
        "crashed_call": running,
        "last_raised_call": last_raised,
        "end": end,
        "counts": {
            "done": len(calls),
            "raised": raised,
            "malformed": malformed,
            "call_records": call_records,
        },
    }


def _tensor_infos(call: dict[str, Any]) -> tuple[TensorInfo, ...]:
    return tuple(
        TensorInfo(
            path=item["path"],
            shape=item["shape"],
            dtype=item["dtype"],
            device=item["device"],
            stride=item["stride"],
            numel=item["numel"],
            element_size=item["element_size"],
            logical_bytes=item["numel"] * item["element_size"],
            storage_offset=item["storage_offset"],
        )
        for item in call["inputs"]
    )


def _input_summaries(call: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Metadata-friendly input list for ``crashed_inputs``/``raised_inputs``."""
    if call is None:
        return []
    return [
        {
            "path": item["path"],
            "shape": list(item["shape"]),
            "dtype": item["dtype"],
            "device": item["device"],
            "stride": (
                list(item["stride"]) if item["stride"] is not None else None
            ),
            "storage_offset": item["storage_offset"],
        }
        for item in call["inputs"]
    ]


def convert_trace(
    trace_path: str | Path,
    output_path: str | Path | None = None,
) -> Path:
    """Write an Excel report for ``trace_path`` and return its path."""
    trace = Path(trace_path)
    parsed = parse_trace(trace)
    header = parsed["header"] or {}
    end = parsed["end"]
    crashed = parsed["crashed_call"]
    raised_call = parsed["last_raised_call"]
    rank = header.get("rank", 0)
    destination = (
        Path(output_path)
        if output_path is not None
        else trace.with_suffix(".xlsx")
    )
    destination = validate_output_path(destination)
    collector = AtenCollector()
    for call in parsed["calls"]:
        collector.record(
            call["op"],
            _tensor_infos(call),
            iteration=call["iteration"],
            scalar_args=call["scalars"],
        )
    metadata: dict[str, Any] = {
        "trace_file": str(trace),
        "trace_tool": header.get("tool", ""),
        "trace_format": header.get("format", ""),
        "trace_kernel_name": header.get("kernel_name", ""),
        "trace_synced": header.get("synced", True),
        "trace_ring_size": header.get("ring_size", 0),
        "trace_pid": header.get("pid", ""),
        "trace_created_at": header.get("created_at", ""),
        "trace_status": (
            "crashed" if crashed is not None
            else "raised" if (raised_call is not None and end is not None)
            else "complete" if end is not None
            else "unfinished"
        ),
        "trace_records_written": (
            end.get("records") if end is not None
            else parsed["counts"]["call_records"]
        ),
        "trace_done_calls": parsed["counts"]["done"],
        "trace_raised_calls": parsed["counts"]["raised"],
        "trace_malformed_lines": parsed["counts"]["malformed"],
        "crashed_op": crashed["op"] if crashed is not None else "",
        "crashed_call_seq": crashed["seq"] if crashed is not None else "",
        "crashed_iteration": (
            crashed["iteration"] if crashed is not None else ""
        ),
        "crashed_thread": crashed["thread"] if crashed is not None else "",
        "crashed_inputs": _input_summaries(crashed),
        "raised_op": raised_call["op"] if raised_call is not None else "",
        "raised_call_seq": (
            raised_call["seq"] if raised_call is not None else ""
        ),
        "raised_iteration": (
            raised_call["iteration"] if raised_call is not None else ""
        ),
        "raised_thread": (
            raised_call["thread"] if raised_call is not None else ""
        ),
        "raised_inputs": _input_summaries(raised_call),
        "iteration_complete": (
            end is not None and crashed is None
        ),
        "target_iter": header.get("target_iter", ""),
        "ops": header.get("ops", []),
        "record_stride": header.get("record_stride", True),
        "record_scalar_args": header.get("record_scalar_args", True),
        "versions": header.get("versions", {}),
        "crash_mode": True,
        "crash_sync": header.get("synced", True),
        "crash_kernel_name": header.get("kernel_name", ""),
        "global_rank": rank,
        "world_size": header.get("world_size", 1),
    }
    return export_collector(
        collector,
        destination,
        metadata=metadata,
        rank=rank,
        record_memory_format=False,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m aten_size_profiler.crash_convert",
        description=(
            "Convert a crash trace (.jsonl) to an Excel report. The one "
            "operator still marked running is treated as the crash site: it "
            "is reported in the metadata and excluded from the statistics."
        ),
    )
    parser.add_argument("trace", help="path to the crash trace (.jsonl)")
    parser.add_argument(
        "output",
        nargs="?",
        help="output Excel path (default: the trace path with .xlsx)",
    )
    arguments = parser.parse_args(argv)
    trace_path = Path(arguments.trace)
    if not trace_path.is_file():
        parser.error(f"trace file not found: {trace_path}")
    try:
        destination = convert_trace(trace_path, arguments.output)
    except ValueError as error:
        parser.error(str(error))
    print(destination)
    return 0


if __name__ == "__main__":
    sys.exit(main())
