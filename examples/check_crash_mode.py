"""Checks for crash-site mode: trace writer, dispatch hooks, converter, auto."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import torch
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["ATEN_SIZE_PROFILER_ENABLED"] = "false"

from aten_size_profiler import ProfilerConfig, load_config
from aten_size_profiler.crash_convert import convert_trace, parse_trace
from aten_size_profiler.crash_trace import (
    RING_SIZE,
    CrashTraceWriter,
    crash_trace_path,
    default_kernel_name,
    environment_versions,
)
from aten_size_profiler.dispatch_mode import AtenSizeMode
from aten_size_profiler.distributed import RankInfo


ENV_PREFIX = "ATEN_SIZE_PROFILER_"
SHEETS = ["summary", "unique_shapes", "detail", "input_tensors", "metadata"]


def _read(path: Path) -> dict[str, list[list]]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        assert workbook.sheetnames == SHEETS, workbook.sheetnames
        report = {}
        for name in SHEETS:
            header, *rows = workbook[name].iter_rows(values_only=True)
            width = len(header)
            report[name] = [list(header)] + [
                list(row) + [None] * (width - len(row)) for row in rows
            ]
        return report
    finally:
        workbook.close()


def _records(report: dict[str, list[list]], sheet: str) -> list[dict]:
    header, *rows = report[sheet]
    return [dict(zip(header, row)) for row in rows]


def _metadata(report: dict[str, list[list]]) -> dict:
    return {row[0]: row[1] for row in report["metadata"][1:]}


def check_config(work_dir: Path) -> None:
    default = ProfilerConfig()
    assert default.crash_mode is False
    assert default.crash_sync is True
    assert default.crash_kernel_name == ""
    assert default.crash_excel is False

    loaded = load_config({}, work_dir)
    assert loaded.crash_mode is False
    assert loaded.crash_sync is True

    env = {
        "ATEN_SIZE_PROFILER_CRASH_MODE": "true",
        "ATEN_SIZE_PROFILER_CRASH_SYNC": "false",
        "ATEN_SIZE_PROFILER_CRASH_KERNEL_NAME": "job-42",
        "ATEN_SIZE_PROFILER_CRASH_EXCEL": "1",
    }
    loaded = load_config(env, work_dir)
    assert loaded.crash_mode is True
    assert loaded.crash_sync is False
    assert loaded.crash_kernel_name == "job-42"
    assert loaded.crash_excel is True

    yaml_path = work_dir / "crash.yaml"
    yaml_path.write_text(
        "crash_mode: true\n"
        "crash_sync: false\n"
        "crash_kernel_name: from-yaml\n"
        "crash_excel: true\n",
        encoding="utf-8",
    )
    environment = {"ATEN_SIZE_PROFILER_CONFIG": str(yaml_path)}
    loaded = load_config(environment, work_dir)
    assert loaded.crash_mode is True
    assert loaded.crash_sync is False
    assert loaded.crash_kernel_name == "from-yaml"
    assert loaded.crash_excel is True
    # Environment overrides YAML.
    loaded = load_config(
        {**environment, "ATEN_SIZE_PROFILER_CRASH_SYNC": "true"},
        work_dir,
    )
    assert loaded.crash_sync is True

    for key, value in (
        ("ATEN_SIZE_PROFILER_CRASH_MODE", "maybe"),
        ("ATEN_SIZE_PROFILER_CRASH_SYNC", "maybe"),
        ("ATEN_SIZE_PROFILER_CRASH_EXCEL", "maybe"),
    ):
        try:
            load_config({key: value}, work_dir)
        except ValueError as error:
            assert "crash" in str(error), error
        else:
            raise AssertionError(f"accepted invalid {key}={value!r}")
    print("config: PASS")


def _calls_in(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_bytes().splitlines()
        if line.startswith(b'{"kind":"call"')
    ]


def check_writer(work_dir: Path) -> None:
    op = {"op": "aten.relu.default", "inputs": [], "scalars": [],
          "iteration": 0, "rank": 0, "thread": 1}

    # Synced: ring of one, status patched to done, end marker at the end.
    excel = work_dir / "synced.xlsx"
    writer = CrashTraceWriter(excel, synced=True)
    for index in range(3):
        token = writer.write_before({**op, "seq_marker": index})
        assert token is not None
        writer.mark_done(token)
    writer.close()
    path = crash_trace_path(excel)
    assert path.name == "synced.jsonl", path
    lines = path.read_bytes().splitlines()
    assert len(lines) == 3, lines  # header, one call, end
    assert b'"kind":"header"' in lines[0]
    call = json.loads(lines[1])
    assert call["status"] == "done   ", call
    assert call["seq"] == 3, call
    end = json.loads(lines[2])
    assert end["records"] == 3, end
    # Close is idempotent.
    writer.close()

    # A status mark names its record by seq, so a repeated mark of an older
    # record leaves the newer one untouched (keep_all appends).
    excel = work_dir / "stale.xlsx"
    writer = CrashTraceWriter(excel, synced=True, keep_all=True)
    first = writer.write_before({**op, "seq_marker": 0})
    second = writer.write_before({**op, "seq_marker": 1})
    writer.mark_done(first)
    writer.mark_done(first)  # repeat: harmless
    assert second is not None
    writer.close()
    calls = _calls_in(crash_trace_path(excel))
    assert [c["status"].strip() for c in calls] == ["done", "running"], calls

    # A raised record survives the operators that follow it: the exception
    # may be caught and the run continues, and the name must not be lost.
    excel = work_dir / "raised_kept.xlsx"
    writer = CrashTraceWriter(excel, synced=True)
    first = writer.write_before({**op, "seq_marker": "raised"})
    writer.mark_raised(first)
    second = writer.write_before({**op, "seq_marker": "after"})
    writer.mark_done(second)
    third = writer.write_before({**op, "seq_marker": "later"})
    writer.mark_done(third)
    writer.close()
    calls = _calls_in(crash_trace_path(excel))
    assert [c["status"].strip() for c in calls] == ["raised", "done"], calls
    assert [c["seq"] for c in calls] == [1, 3], calls
    parsed = parse_trace(crash_trace_path(excel))
    assert parsed["counts"]["raised"] == 1, parsed["counts"]
    assert parsed["last_raised_call"]["op"] == "aten.relu.default", parsed

    # Compaction keeps a raised record that aged out of the unsynced ring.
    excel = work_dir / "raised_ring.xlsx"
    writer = CrashTraceWriter(excel, synced=False)
    writer.mark_raised(writer.write_before(op))
    for _ in range(200):
        writer.mark_done(writer.write_before(op))
    writer.close()
    calls = _calls_in(crash_trace_path(excel))
    assert calls[0]["status"] == "raised ", calls[0]
    assert len(calls) == RING_SIZE + 1, len(calls)

    # Unsynced: append + compaction; a finished file keeps the newest 64.
    excel = work_dir / "ring.xlsx"
    writer = CrashTraceWriter(excel, synced=False)
    for index in range(200):
        token = writer.write_before({**op, "seq_marker": index})
        writer.mark_done(token)
    writer.close()
    path = crash_trace_path(excel)
    calls = _calls_in(path)
    assert len(calls) == 64, len(calls)
    assert [c["seq"] for c in calls] == list(range(137, 201)), (
        calls[0]["seq"], calls[-1]["seq"]
    )
    assert all(c["status"] == "done   " for c in calls)

    # Reopening truncates: the trace reflects the newest run only.
    excel = work_dir / "reopen.xlsx"
    CrashTraceWriter(excel, synced=True).close()
    writer = CrashTraceWriter(excel, synced=True)
    token = writer.write_before(op)
    writer.mark_done(token)
    writer.close()
    parsed = parse_trace(crash_trace_path(excel))
    assert parsed["counts"]["done"] == 1, parsed["counts"]
    assert parsed["end"] is not None

    # Forked child: the inherited writer is a no-op (pid guard).
    if hasattr(os, "fork"):
        excel = work_dir / "fork.xlsx"
        writer = CrashTraceWriter(excel, synced=True, keep_all=True)
        token = writer.write_before(op)
        writer.mark_done(token)
        read_fd, write_fd = os.pipe()
        pid = os.fork()
        if pid == 0:  # pragma: no cover - child
            try:
                result = writer.write_before(op)
                os.write(write_fd, b"none" if result is None else b"written")
            finally:
                os._exit(0)
        os.close(write_fd)
        observed = os.read(read_fd, 16)
        os.close(read_fd)
        os.waitpid(pid, 0)
        assert observed == b"none", observed
        writer.close()
        assert len(_calls_in(crash_trace_path(excel))) == 1

    # Rank suffix follows the process group, which may initialize late
    # (mp.spawn): the file reopens once the rank is known.
    import aten_size_profiler.crash_trace as trace_module

    excel = work_dir / "late_rank.xlsx"
    writer = CrashTraceWriter(excel, synced=True, keep_all=True)
    early = writer.write_before(op)
    assert writer.path is not None
    assert writer.path.name == "late_rank.jsonl", writer.path
    original_get_rank_info = trace_module.get_rank_info
    trace_module.get_rank_info = lambda: RankInfo(
        rank=1, world_size=2, local_rank=1, initialized=True,
    )
    try:
        late = writer.write_before(op)
        assert writer.path is not None
        assert writer.path.name == "late_rank_rank1.jsonl", writer.path
        # The token from before the reopen must not patch the new file.
        writer.mark_done(early)
        rank_one = _calls_in(writer.path)
        assert [c["status"].strip() for c in rank_one] == ["running"], rank_one
        writer.mark_done(late)
        assert _calls_in(writer.path)[0]["status"] == "done   "
    finally:
        trace_module.get_rank_info = original_get_rank_info
    writer.close()

    # Paths and header metadata.
    assert crash_trace_path("x/report.xlsx").name == "report.jsonl"
    ranked = crash_trace_path(
        "x/report.xlsx", RankInfo(rank=3, world_size=4),
    )
    assert ranked.name == "report_rank3.jsonl", ranked
    previous = {
        name: os.environ.get(name)
        for name in ("SLURM_JOB_NAME", "PBS_JOBNAME", "JOB_NAME")
    }
    try:
        for name in previous:
            os.environ.pop(name, None)
        assert default_kernel_name() == ""
        os.environ["JOB_NAME"] = "  train_job  "
        assert default_kernel_name() == "train_job"
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    versions = environment_versions()
    assert versions["pytorch"] == str(torch.__version__), versions
    assert "python" in versions
    print("writer: PASS")


def check_dispatch(work_dir: Path) -> None:
    op = {"op": "aten.relu.default", "inputs": [], "scalars": [],
          "iteration": 0, "rank": 0, "thread": 1}

    def run(model, *, keep_calls: bool):
        excel = work_dir / f"dispatch_{keep_calls}.xlsx"
        writer = CrashTraceWriter(excel, synced=True, keep_all=True)
        mode = AtenSizeMode(
            crash_writer=writer,
            crash_collect_calls=keep_calls,
        )
        with mode:
            model()
        writer.close()
        return mode, parse_trace(crash_trace_path(excel))

    for device in ("cpu", "cuda"):
        if device == "cuda" and not torch.cuda.is_available():
            continue
        matrix = torch.randn(4, 6, device=device)
        vector = torch.randn(6, device=device)

        def model() -> None:
            torch.mm(matrix, matrix.t())
            torch.add(matrix, vector)
            torch.relu(matrix)

        expected_ops = [
            "aten.t.default", "aten.mm.default", "aten.add.Tensor",
            "aten.relu.default",
        ]
        keep_all_mode, parsed = run(model, keep_calls=True)
        assert [c["op"] for c in parsed["calls"]] == expected_ops, (
            [c["op"] for c in parsed["calls"]]
        )
        # Only CUDA records are synchronized; the record says which.
        expected_synced = device == "cuda"
        assert all(c["synced"] is expected_synced for c in parsed["calls"])
        assert parsed["crashed_call"] is None
        # Input details for the crash record include the storage offset.
        mm_record = next(
            c for c in parsed["calls"] if c["op"] == "aten.mm.default"
        )
        assert len(mm_record["inputs"]) == 2, mm_record
        for item in mm_record["inputs"]:
            assert item["storage_offset"] == 0, item
            assert item["device"].startswith(device), item
        # The Excel-bound collector saw the same calls in the same order.
        assert [c.op_name for c in keep_all_mode.collector.calls] == (
            expected_ops
        )
        # Crash mode without the Excel report keeps no calls (bounded memory).
        skipped_mode, skipped = run(model, keep_calls=False)
        assert skipped_mode.collector.calls == []
        assert [c["op"] for c in skipped["calls"]] == expected_ops

        # Exceptions: the record is marked raised and the error propagates.
        bad = torch.randn(3, 3, device=device)
        excel = work_dir / f"dispatch_raise_{device}.xlsx"
        writer = CrashTraceWriter(excel, synced=True, keep_all=True)
        mode = AtenSizeMode(crash_writer=writer, crash_collect_calls=True)
        try:
            with mode:
                torch.mm(matrix, bad)
        except RuntimeError:
            pass
        else:
            raise AssertionError("expected RuntimeError")
        writer.close()
        parsed = parse_trace(crash_trace_path(excel))
        assert parsed["counts"]["raised"] == 1, parsed["counts"]
        assert parsed["crashed_call"] is None
        assert parsed["calls"] == []
        assert mode.collector.calls == []
        # A real (non-fabricated) raised call is reported in the converted
        # metadata, distinct from crashed_* and from a clean "complete".
        assert parsed["last_raised_call"]["op"] == "aten.mm.default"
        report = _read(convert_trace(crash_trace_path(excel)))
        metadata = _metadata(report)
        assert metadata["trace_status"] == "raised", metadata["trace_status"]
        assert metadata["raised_op"] == "aten.mm.default", metadata
        assert metadata["raised_call_seq"] == 1, metadata
        assert len(json.loads(metadata["raised_inputs"])) == 2, metadata
        # Empty-string metadata cells read back as None via openpyxl.
        assert metadata["crashed_op"] in ("", None), metadata
        assert metadata["trace_raised_calls"] == 1, metadata

        # Ops filter narrows what the trace records.
        excel = work_dir / f"dispatch_ops_{device}.xlsx"
        writer = CrashTraceWriter(excel, synced=True, keep_all=True)
        with AtenSizeMode(crash_writer=writer, ops=["aten.relu.default"]):
            torch.mm(matrix, matrix.t())
            torch.relu(matrix)
        writer.close()
        assert [
            c["op"] for c in parse_trace(crash_trace_path(excel))["calls"]
        ] == ["aten.relu.default"]

        # A disabled mode records nothing.
        excel = work_dir / f"dispatch_off_{device}.xlsx"
        writer = CrashTraceWriter(excel, synced=True, keep_all=True)
        mode = AtenSizeMode(crash_writer=writer, enabled=False)
        with mode:
            torch.relu(matrix)
        assert mode.collector.calls == []
        writer.close()
        assert parse_trace(crash_trace_path(excel))["calls"] == []

    # Fabricated crash: the last running record becomes the crash site.
    excel = work_dir / "fabricated.xlsx"
    writer = CrashTraceWriter(excel, synced=True, keep_all=True)

    def task(index: int) -> dict:
        return {**op, "iteration": index}

    writer.mark_done(writer.write_before(task(0)))
    writer.mark_done(writer.write_before(task(1)))
    writer.write_before(task(2))  # never marked: the operator "crashed"
    writer.close()
    path = crash_trace_path(excel)
    parsed = parse_trace(path)
    assert [c["iteration"] for c in parsed["calls"]] == [0, 1], parsed
    assert parsed["crashed_call"]["iteration"] == 2
    assert parsed["crashed_call"]["op"] == "aten.relu.default"
    report = _read(convert_trace(path))
    metadata = _metadata(report)
    assert metadata["trace_status"] == "crashed", metadata["trace_status"]
    assert metadata["crashed_op"] == "aten.relu.default"
    assert metadata["crashed_iteration"] == 2
    assert metadata["iteration_complete"] is False
    assert [row["op_name"] for row in _records(report, "detail")] == [
        "aten.relu.default", "aten.relu.default",
    ]
    assert all(row["iteration"] in (0, 1)
               for row in _records(report, "detail"))

    # Fabricated raised-only trace: the process survives (clean end marker),
    # but one operator raised a Python exception along the way. That must
    # not be reported as a plain "complete" run.
    excel = work_dir / "fabricated_raised.xlsx"
    writer = CrashTraceWriter(excel, synced=True, keep_all=True)
    writer.mark_done(writer.write_before(task(0)))
    writer.mark_raised(writer.write_before(task(1)))
    writer.mark_done(writer.write_before(task(2)))
    writer.close()
    path = crash_trace_path(excel)
    parsed = parse_trace(path)
    assert parsed["crashed_call"] is None, parsed["crashed_call"]
    assert parsed["last_raised_call"]["iteration"] == 1
    report = _read(convert_trace(path))
    metadata = _metadata(report)
    assert metadata["trace_status"] == "raised", metadata["trace_status"]
    assert metadata["crashed_op"] in ("", None), metadata
    assert metadata["raised_op"] == "aten.relu.default", metadata
    assert metadata["raised_iteration"] == 1, metadata
    assert metadata["iteration_complete"] is True, metadata
    # The raised call is not counted among the done calls.
    assert [row["iteration"] for row in _records(report, "detail")] == [
        0, 2,
    ]

    # A raised call followed later by a real crash: crashed_* still wins
    # for trace_status, but the earlier raised_op is not lost.
    excel = work_dir / "fabricated_raised_then_crashed.xlsx"
    writer = CrashTraceWriter(excel, synced=True, keep_all=True)
    writer.mark_raised(writer.write_before(task(0)))
    writer.mark_done(writer.write_before(task(1)))
    writer.write_before(task(2))  # never marked: the real crash site
    writer.close()
    path = crash_trace_path(excel)
    report = _read(convert_trace(path))
    metadata = _metadata(report)
    assert metadata["trace_status"] == "crashed", metadata["trace_status"]
    assert metadata["crashed_iteration"] == 2, metadata
    assert metadata["raised_op"] == "aten.relu.default", metadata
    assert metadata["raised_iteration"] == 0, metadata

    # Clean trace: end marker, complete iteration, default output path.
    excel = work_dir / "clean_convert.xlsx"
    writer = CrashTraceWriter(excel, synced=True, keep_all=True)
    writer.mark_done(writer.write_before(task(0)))
    writer.close()
    path = crash_trace_path(excel)
    report = _read(convert_trace(path))
    metadata = _metadata(report)
    assert metadata["trace_status"] == "complete", metadata
    assert metadata["iteration_complete"] is True
    assert metadata["crashed_op"] in ("", None)
    assert path.with_suffix(".xlsx").exists()

    # Torn tail line (killed mid-write) is ignored by the parser.
    path.write_bytes(path.read_bytes() + b'{"kind":"call","status":"run')
    parsed = parse_trace(path)
    assert parsed["counts"]["malformed"] == 1, parsed["counts"]
    assert parsed["counts"]["done"] == 1
    # Recording that turns back on owes one synchronization before its first
    # record: work queued while recording was off must surface first, or its
    # fault would be blamed on the operator this record names.
    excel = work_dir / "resync.xlsx"
    writer = CrashTraceWriter(excel, synced=True)
    mode = AtenSizeMode(enabled=False, crash_writer=writer)
    with mode:
        torch.add(torch.randn(2), torch.randn(2))
    assert mode._resync_on_enable is True
    mode.enabled = True
    with mode:
        torch.add(torch.randn(2), torch.randn(2))
    assert mode._resync_on_enable is False
    writer.close()

    print("dispatch: PASS")


AUTO_SOURCE = """
import os
import torch

matrix = torch.randn(4, 6)
torch.mm(matrix, matrix.t())

import aten_size_profiler as profiler

for _ in range(2):
    torch.mm(matrix, matrix.t())
    torch.relu(matrix)

if os.environ.get("CRASH_TEST_KILL"):
    os._exit(1)
path = profiler.stop_profiler()
print("OUTPUT", path)
print("STATUS", profiler.get_status()["output_path"])
"""


def _run_auto(
    name: str,
    work_dir: Path,
    **environment_updates: str,
) -> subprocess.CompletedProcess:
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(ENV_PREFIX)
    }
    environment.update(
        PYTHONPATH=str(ROOT),
        ATEN_SIZE_PROFILER_OUTPUT_DIR=str(work_dir),
        ATEN_SIZE_PROFILER_OUTPUT_FILENAME=f"{name}.xlsx",
    )
    environment.update(environment_updates)
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(AUTO_SOURCE)],
        cwd=work_dir,
        env=environment,
        text=True,
        capture_output=True,
        timeout=240,
    )


def _converted_metadata(trace_path: Path) -> dict:
    report = _read(convert_trace(trace_path))
    return _metadata(report)


LOOP_OPS = ["aten.t.default", "aten.mm.default", "aten.relu.default"] * 2


def check_auto(work_dir: Path) -> None:
    # Crash mode without the Excel report: the trace is the only output.
    # Synced mode keeps just the newest record; the end marker counts all.
    result = _run_auto(
        "auto_plain", work_dir,
        ATEN_SIZE_PROFILER_CRASH_MODE="true",
        ATEN_SIZE_PROFILER_CRASH_KERNEL_NAME="kernel-X",
    )
    assert result.returncode == 0, result.stderr
    assert "OUTPUT None" in result.stdout, result.stdout
    trace = work_dir / "auto_plain.jsonl"
    assert trace.is_file()
    assert not (work_dir / "auto_plain.xlsx").exists()
    parsed = parse_trace(trace)
    assert parsed["header"]["kernel_name"] == "kernel-X"
    assert parsed["end"] is not None
    assert parsed["end"]["records"] == 6, parsed["end"]
    assert [c["op"] for c in parsed["calls"]] == ["aten.relu.default"], (
        [c["op"] for c in parsed["calls"]]
    )
    assert parsed["calls"][0]["seq"] == 6
    metadata = _converted_metadata(trace)
    assert metadata["trace_status"] == "complete"
    assert metadata["iteration_complete"] is True

    # Crash mode with the Excel report: partial data is exported on clean exit.
    result = _run_auto(
        "auto_excel", work_dir,
        ATEN_SIZE_PROFILER_CRASH_MODE="true",
        ATEN_SIZE_PROFILER_CRASH_EXCEL="true",
    )
    assert result.returncode == 0, result.stderr
    assert "OUTPUT None" not in result.stdout, result.stdout
    report = _read(work_dir / "auto_excel.xlsx")
    metadata = _metadata(report)
    assert metadata["crash_mode"] is True, metadata
    assert metadata["crash_excel"] is True
    assert metadata["crash_trace_file"] == str(work_dir / "auto_excel.jsonl")
    # No iteration controller here, so this field is empty, not True.
    assert metadata["iteration_complete"] in ("", None), metadata
    assert [row["op_name"] for row in _records(report, "detail")] == (
        LOOP_OPS
    ), [row["op_name"] for row in _records(report, "detail")]

    # Killed process: no end marker, no Excel; the converter rebuilds it.
    result = _run_auto(
        "auto_kill", work_dir,
        ATEN_SIZE_PROFILER_CRASH_MODE="true",
        ATEN_SIZE_PROFILER_CRASH_EXCEL="true",
        CRASH_TEST_KILL="1",
    )
    assert result.returncode == 1, result.returncode
    assert not (work_dir / "auto_kill.xlsx").exists()
    trace = work_dir / "auto_kill.jsonl"
    parsed = parse_trace(trace)
    assert parsed["end"] is None
    assert parsed["crashed_call"] is None
    assert [c["op"] for c in parsed["calls"]] == LOOP_OPS, parsed["calls"]
    metadata = _converted_metadata(trace)
    assert metadata["trace_status"] == "unfinished", metadata["trace_status"]
    assert metadata["iteration_complete"] is False

    # CLI: the converter prints the Excel path it wrote.
    output = work_dir / "converted" / "auto_kill.xlsx"
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(ENV_PREFIX)
    }
    environment["PYTHONPATH"] = str(ROOT)
    result = subprocess.run(
        [
            sys.executable, "-m", "aten_size_profiler.crash_convert",
            str(trace), str(output),
        ],
        cwd=work_dir,
        env=environment,
        text=True,
        capture_output=True,
        timeout=240,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(output), result.stdout
    assert output.is_file()
    missing = subprocess.run(
        [
            sys.executable, "-m", "aten_size_profiler.crash_convert",
            str(work_dir / "missing.jsonl"),
        ],
        cwd=work_dir,
        env=environment,
        text=True,
        capture_output=True,
        timeout=240,
    )
    assert missing.returncode == 2, missing.returncode

    # Defaults unchanged: no crash mode, no trace file.
    result = _run_auto("auto_normal", work_dir)
    assert result.returncode == 0, result.stderr
    assert (work_dir / "auto_normal.xlsx").is_file()
    assert not (work_dir / "auto_normal.jsonl").exists()
    metadata = _metadata(_read(work_dir / "auto_normal.xlsx"))
    assert metadata["crash_mode"] is False, metadata["crash_mode"]
    print("auto: PASS")


def check_tool_cli(work_dir: Path) -> None:
    """The converter must not start the profiler or rewrite the trace.

    ``python -m aten_size_profiler.crash_convert`` imports the package, and
    importing starts the profiler. With crash mode still exported in the job
    environment that made the command open the very trace it was given and,
    on exit, rewrite it as an empty run -- losing the crash site.
    """
    excel = work_dir / "tool_cli.xlsx"
    writer = CrashTraceWriter(excel, synced=True, keep_all=True)
    record = {
        "op": "aten.index_select.default",
        "inputs": [],
        "scalars": [],
        "iteration": None,
        "rank": 0,
        "thread": 1,
        "synced": True,
    }
    writer.write_before(record)  # never marked: the crash site
    writer.close()
    trace = crash_trace_path(excel)
    before = trace.read_bytes()

    environment = dict(os.environ)
    environment.update(
        {
            "ATEN_SIZE_PROFILER_ENABLED": "true",
            "ATEN_SIZE_PROFILER_CRASH_MODE": "true",
            "ATEN_SIZE_PROFILER_CRASH_EXCEL": "true",
            "ATEN_SIZE_PROFILER_OUTPUT_DIR": str(work_dir),
            "ATEN_SIZE_PROFILER_OUTPUT_FILENAME": excel.name,
            "PYTHONPATH": os.pathsep.join(
                [str(ROOT), environment.get("PYTHONPATH", "")]
            ).strip(os.pathsep),
        }
    )
    result = subprocess.run(
        [sys.executable, "-m", "aten_size_profiler.crash_convert", str(trace)],
        capture_output=True,
        text=True,
        env=environment,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert trace.read_bytes() == before, (
        "the converter rewrote the trace it was asked to read"
    )
    metadata = _metadata(_read(trace.with_suffix(".xlsx")))
    assert metadata["trace_status"] == "crashed", metadata
    assert metadata["crashed_op"] == "aten.index_select.default", metadata


def run() -> None:
    with tempfile.TemporaryDirectory(prefix="aten-crash-mode-") as path:
        work_dir = Path(path)
        check_config(work_dir)
        check_writer(work_dir)
        check_dispatch(work_dir)
        check_auto(work_dir)
        check_tool_cli(work_dir)
    print("CRASH MODE TEST PASS")


if __name__ == "__main__":
    run()
