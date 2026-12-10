"""Crash-site tracing: write each ATen call to disk before it runs.

The point is a kernel that kills the process (invalid memory access and the
like): ``atexit`` never runs, so the report has to be written incrementally. A
call record is written with status ``"running"`` *before* the operator
executes and patched in place to ``"done   "`` / ``"raised "`` after it
returns or raises. If the process dies, the last record still marked
``"running"`` names the operator that was executing.

The trace is one JSON object per line: a header line, one line per traced
call, and an end marker appended when the process shuts down cleanly. Statuses
are three space-padded seven-byte strings patched through ``os.pwrite``, so
the file is valid JSON at every instant and a status never changes the width
of its line. The status field precedes ``seq``, and every call line starts
with the same prefix, so a status sits at ``STATUS_OFFSET`` from the start of
its line. ``seq`` increases monotonically, which lets a reader pick the newest
intact record even after a torn tail write.

With sync on (the default) the tool synchronizes around every traced call, so
at most one record is "running"; the file keeps the header plus only that
record. With sync off the file keeps the newest ``RING_SIZE`` records, and
each call's ``synced`` field says whether the tool synchronized that call,
i.e. whether its record is exact or only a range hint.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import platform
import threading
import time
from pathlib import Path
from typing import Any

import torch

from .distributed import RankInfo, get_rank_info, ranked_output_path


TRACE_EXTENSION = ".jsonl"
TOOL_NAME = "aten_size_profiler"
FORMAT_VERSION = 1
HEADER_KIND = "header"
CALL_KIND = "call"
END_KIND = "end"
RUNNING_STATUS = "running"
DONE_STATUS = "done   "
RAISED_STATUS = "raised "
STATUS_WIDTH = 7
RING_SIZE = 64
# Unsynced records are appended; when the file holds this many call records
# it is rebuilt down to the newest RING_SIZE.
COMPACT_THRESHOLD = RING_SIZE * 2

_STATUS_PREFIX = b'{"kind":"call","status":"'
# Byte offset of the seven status characters within any call record.
STATUS_OFFSET = len(_STATUS_PREFIX)
_SEQ_PREFIX = b'","seq":'

# Batch-system variables that identify the user's job; the first non-empty
# one becomes the default kernel name.
_JOB_NAME_VARIABLES = ("SLURM_JOB_NAME", "PBS_JOBNAME", "JOB_NAME")
_DTK_VERSION_FILE = Path("/opt/dtk/.info/version-dev")


def crash_trace_path(
    excel_path: str | Path,
    rank_info: RankInfo | None = None,
) -> Path:
    """Trace file next to the Excel report, with the same rank suffix."""
    path = Path(excel_path)
    return ranked_output_path(path.with_suffix(TRACE_EXTENSION), rank_info)


def default_kernel_name() -> str:
    """Best-effort job name from the batch system environment."""
    for name in _JOB_NAME_VARIABLES:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def environment_versions() -> dict[str, str]:
    """Versions of the Python/PyTorch/HIP stack, best effort."""
    versions = {
        "python": platform.python_version(),
        "pytorch": str(torch.__version__),
    }
    torch_version = torch.version
    hip = getattr(torch_version, "hip", None)
    if hip:
        versions["hip"] = str(hip)
        rocm = getattr(torch_version, "rocm", None)
        if rocm:
            versions["rocm"] = str(rocm)
    cuda = getattr(torch_version, "cuda", None)
    if cuda:
        versions["cuda"] = str(cuda)
    dtk = getattr(torch_version, "dtk", None)
    if not dtk:
        try:
            dtk = _DTK_VERSION_FILE.read_text(
                encoding="utf-8", errors="replace"
            ).strip()
        except OSError:
            dtk = None
    if dtk:
        versions["dtk"] = str(dtk)[:64]
    return versions


def _should_own_trace_file() -> bool:
    """Decide whether this process writes its own trace file.

    Forked children such as DataLoader workers with the ``fork`` start method
    inherit the parent's profiler state but would interleave writes into the
    parent's file at the wrong rank, so they are skipped. Spawned children
    start a fresh interpreter (the profiler is started there by importing the
    module again, as it is for the Excel report) and own their file.
    """
    try:
        import multiprocessing

        return multiprocessing.current_process().name == "MainProcess"
    except Exception:  # pragma: no cover - multiprocessing unavailable
        return True


@dataclass
class _RingEntry:
    """One kept call line and the file offset of its first byte."""

    position: int
    data: bytearray


class CrashTraceWriter:
    """Append-write crash trace for one process.

    The file is created on first use rather than at construction, so the rank
    suffix comes from the process group state at recording time: ``mp.spawn``
    workers only learn their rank after ``init_process_group``, and a
    DataLoader fork before that must not open rank 0's file. If the file was
    opened before the process group initialized, it is reopened (and the
    records kept so far are dropped) once the rank becomes known.

    A process either owns its trace file and writes to it, or it is a child
    process and the writer is a no-op: ``write_before`` returns None and
    ``mark_done``/``mark_raised`` do nothing.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        synced: bool,
        kernel_name: str = "",
        metadata: dict[str, Any] | None = None,
        keep_all: bool = False,
    ) -> None:
        # ``path`` is the Excel output path; the trace goes next to it with
        # the same rank suffix and a ``.jsonl`` extension.
        self.excel_path = Path(path)
        self.path: Path | None = None
        self.synced = synced
        self.kernel_name = kernel_name
        self.metadata = dict(metadata or {})
        self.keep_all = keep_all
        self.owns_file = _should_own_trace_file()
        self.seq = 0
        self.records_written = 0
        # ``keep_all`` appends every record; otherwise the newest RING_SIZE
        # call lines are kept. The ring doubles as the authoritative copy of
        # kept records: unsynced files are compacted from it, and a status
        # patch updates both the file and the ring entry.
        self._ring: list[_RingEntry] = []
        # The newest record marked ``raised``. A record that threw must not
        # be overwritten by whatever runs next (an exception caught higher up
        # lets the run continue), so it is kept alongside the ring.
        self._pinned: _RingEntry | None = None
        self._in_file_records = 0
        self._header_bytes = b""
        self._fd: int | None = None
        self._opened_rank_info: RankInfo | None = None
        # Bumped on reopen; tokens from an older generation must not patch
        # the new file, where their offsets are meaningless.
        self._generation = 0
        self._pid = os.getpid()
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        """Whether this process writes records (the file opens lazily)."""
        return self.owns_file

    # -- file handling -----------------------------------------------------

    def _header_payload(self, rank_info: RankInfo) -> dict[str, Any]:
        header = {
            "tool": TOOL_NAME,
            "format": FORMAT_VERSION,
            "synced": self.synced,
            "keep_all": self.keep_all,
            "ring_size": 0 if self.keep_all else (
                1 if self.synced else RING_SIZE
            ),
            "kernel_name": self.kernel_name,
            "rank": rank_info.rank,
            "world_size": rank_info.world_size,
            "pid": self._pid,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        header.update(self.metadata)
        return header

    def _ensure_open(self) -> None:
        if self._fd is not None or not self.owns_file:
            return
        rank_info = get_rank_info()
        path = crash_trace_path(self.excel_path, rank_info)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        header_bytes = self._build_frame(
            HEADER_KIND,
            DONE_STATUS,
            self.seq,
            self._header_payload(rank_info),
        )
        self.path = path
        self._fd = fd
        self._header_bytes = header_bytes
        self._opened_rank_info = rank_info
        self._ring = []
        self._pinned = None
        self._in_file_records = 0
        self._generation += 1
        # Every rewrite of the call area starts after these exact bytes, so
        # the ring offsets computed from its length stay valid.
        self._write_at(self._header_bytes, 0, shrink=False)

    def _sync_rank(self) -> None:
        """Reopen when the rank became known after the file was opened."""
        if self._fd is None or self._opened_rank_info is None:
            return
        rank_info = get_rank_info()
        if rank_info == self._opened_rank_info:
            return
        self._close_fd()
        self._ensure_open()

    def _build_frame(
        self,
        kind: str,
        status: str,
        seq: int,
        payload: dict[str, Any],
    ) -> bytes:
        if kind == CALL_KIND:
            head = _STATUS_PREFIX
        else:
            head = (
                b'{"kind":'
                + json.dumps(kind).encode()
                + b',"status":"'
            )
        parts = [
            head,
            status.encode(),
            _SEQ_PREFIX,
            str(seq).encode(),
        ]
        for key, value in payload.items():
            try:
                encoded = json.dumps(
                    value, ensure_ascii=False, separators=(",", ":")
                )
            except (TypeError, ValueError):
                encoded = json.dumps(repr(value))
            parts.append(b"," + json.dumps(key).encode())
            parts.append(b":" + encoded.encode())
        parts.append(b"}\n")
        return b"".join(parts)

    def _write_at(self, data: bytes, offset: int, *, shrink: bool) -> None:
        if self._fd is None:
            return
        view = memoryview(data)
        while view:
            written = os.pwrite(self._fd, view, offset)
            offset += written
            view = view[written:]
        if shrink:
            os.ftruncate(self._fd, offset)

    def _end_offset(self) -> int:
        if self._fd is None:
            return 0
        return os.lseek(self._fd, 0, os.SEEK_END)

    def _compact(self) -> None:
        """Rebuild the file as header plus the kept ring."""
        entries = self._ring
        if self._pinned is not None and not any(
            entry is self._pinned for entry in entries
        ):
            # A raised record evicted by the ring still names the operator
            # that threw, so it stays at the head of the file.
            entries = [self._pinned, *entries]
        offset = len(self._header_bytes)
        for entry in entries:
            entry.position = offset
            offset += len(entry.data)
        self._write_at(
            b"".join([self._header_bytes, *(e.data for e in entries)]),
            0,
            shrink=True,
        )
        self._in_file_records = len(entries)

    def _entry_for_seq(self, seq: int) -> _RingEntry | None:
        prefix = _SEQ_PREFIX + str(seq).encode() + b","
        for entry in self._ring:
            start = STATUS_OFFSET + STATUS_WIDTH
            if bytes(entry.data[start:start + len(prefix)]) == prefix:
                return entry
        return None

    # -- public API --------------------------------------------------------

    def prepare(self) -> None:
        """Open the trace and write its header without recording a call.

        Used before a boundary synchronization: if a fault queued outside the
        recording window surfaces there, the file still exists and says the
        trace was installed, instead of vanishing along with the process.
        """
        if not self.owns_file:
            return
        with self._lock:
            self._sync_rank()
            try:
                self._ensure_open()
            except OSError:
                self.owns_file = False

    def write_before(
        self,
        record: dict[str, Any],
    ) -> tuple[int, int, int] | None:
        """Write a ``running`` call record.

        Returns a token for ``mark_done``/``mark_raised``: the file
        generation, the record's sequence number and its status byte offset.
        Returns None when this process does not own the file or the write
        failed.
        """
        if not self.owns_file or os.getpid() != self._pid:
            return None
        with self._lock:
            self._sync_rank()
            try:
                self._ensure_open()
            except OSError:
                self.owns_file = False
                return None
            if self._fd is None:
                return None
            try:
                seq = self.seq + 1
                line = self._build_frame(
                    CALL_KIND, RUNNING_STATUS, seq,
                    {"call_id": seq, **record},
                )
                generation = self._generation
                self.seq = seq
                self.records_written += 1
                if self.keep_all:
                    position = self._end_offset()
                    self._write_at(line, position, shrink=False)
                    return generation, seq, position + STATUS_OFFSET
                if self.synced:
                    # Ring of one, plus the newest record that raised: the
                    # operator that threw keeps its line even though the run
                    # carried on afterwards.
                    prefix = self._header_bytes
                    kept = []
                    if self._pinned is not None:
                        kept.append(self._pinned)
                        prefix += bytes(self._pinned.data)
                    position = len(prefix)
                    self._write_at(
                        prefix + line, 0, shrink=True
                    )
                    self._ring = kept + [_RingEntry(position, bytearray(line))]
                    self._in_file_records = len(self._ring)
                    return generation, seq, position + STATUS_OFFSET
                position = self._end_offset()
                self._write_at(line, position, shrink=False)
                self._ring.append(_RingEntry(position, bytearray(line)))
                del self._ring[:-RING_SIZE]
                self._in_file_records += 1
                if self._in_file_records >= COMPACT_THRESHOLD:
                    self._compact()
                    position = self._ring[-1].position
                return generation, seq, position + STATUS_OFFSET
            except OSError:
                # Never let tracing itself abort the training run.
                self._close_fd()
                self.owns_file = False
                return None

    def mark_done(self, token: tuple[int, int, int] | None) -> None:
        self._mark(token, DONE_STATUS)

    def mark_raised(self, token: tuple[int, int, int] | None) -> None:
        self._mark(token, RAISED_STATUS)

    def _mark(self, token: tuple[int, int, int] | None, status: str) -> None:
        if token is None or self._fd is None or os.getpid() != self._pid:
            return
        generation, seq, hint = token
        with self._lock:
            if self._fd is None or generation != self._generation:
                return
            try:
                encoded = status.encode()
                if self.keep_all:
                    # Appended records never move.
                    os.pwrite(self._fd, encoded, hint)
                    return
                entry = self._entry_for_seq(seq)
                if entry is None:
                    # Evicted (or replaced by a newer record): nothing to mark.
                    return
                entry.data[
                    STATUS_OFFSET:STATUS_OFFSET + STATUS_WIDTH
                ] = encoded
                os.pwrite(
                    self._fd,
                    encoded,
                    entry.position + STATUS_OFFSET,
                )
                if status == RAISED_STATUS:
                    self._pinned = entry
            except OSError:
                pass

    def close(self, *, crashed_call_seq: int | None = None) -> None:
        """Append the end marker and close the file."""
        if not self.owns_file:
            return
        with self._lock:
            try:
                # A clean shutdown that never recorded still leaves a header
                # and an end marker, so the file itself is the evidence that
                # the trace was installed.
                self._sync_rank()
                self._ensure_open()
            except OSError:
                pass
            if self._fd is not None:
                try:
                    # A forked child shares the fd but must not append to the
                    # parent's file.
                    if os.getpid() == self._pid:
                        if not self.keep_all:
                            # Bounded finished file: header, the kept ring,
                            # then the end marker.
                            self._compact()
                        end = {
                            "records": self.records_written,
                            **({} if crashed_call_seq is None else {
                                "crashed_call_seq": crashed_call_seq,
                            }),
                        }
                        self._write_at(
                            self._build_frame(
                                END_KIND,
                                DONE_STATUS,
                                self.seq + 1,
                                end,
                            ),
                            self._end_offset(),
                            shrink=False,
                        )
                except OSError:
                    pass
                finally:
                    self._close_fd()

    def _close_fd(self) -> None:
        if self._fd is not None:
            fd, self._fd = self._fd, None
            try:
                os.close(fd)
            except OSError:
                pass

    def __del__(self) -> None:  # pragma: no cover - best effort only
        try:
            self._close_fd()
        except Exception:
            pass
