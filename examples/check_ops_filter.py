"""Checks for the ops filter: parsing, matching, warnings and metadata."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import textwrap
import warnings
from pathlib import Path

import torch
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["ATEN_SIZE_PROFILER_ENABLED"] = "false"

from aten_size_profiler import (
    AtenSizeMode,
    ProfilerConfig,
    export_collector,
    load_config,
)
from aten_size_profiler.config import parse_ops
from aten_size_profiler.dispatch_mode import op_name_matches


ENV_NAME = "ATEN_SIZE_PROFILER_OPS"
SHEETS = ["summary", "unique_shapes", "detail", "input_tensors", "metadata"]


def _devices() -> list[torch.device]:
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    return devices


def check_parse() -> None:
    assert parse_ops(None) == ()
    assert parse_ops("") == ()
    assert parse_ops(" , , ") == ()
    assert parse_ops([]) == ()
    assert parse_ops("aten.mm") == ("aten.mm",)
    assert parse_ops(" aten.mm , aten.add.Tensor ,") == (
        "aten.mm", "aten.add.Tensor",
    )
    assert parse_ops(["aten.mm", "aten.mm", "aten.add.Tensor"]) == (
        "aten.mm", "aten.add.Tensor",
    )
    assert parse_ops(("aten.mm.default",)) == ("aten.mm.default",)
    # Operator and overload are the only accepted depths.
    for value in (
        "mm", "aten", "aten.mm.default.out", "aten..default", "aten.mm.",
        ".mm", "aten.mm .default", "aten. mm", "aten .mm",
    ):
        for source in (value, [value]):
            try:
                parse_ops(source)
            except ValueError as error:
                assert "ops entries" in str(error), (value, error)
            else:
                raise AssertionError(f"accepted invalid ops entry {value!r}")
    for value in (1, 1.5, {"aten.mm"}, ["aten.mm", 1]):
        try:
            parse_ops(value)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted non-string ops {value!r}")
    print("parse: PASS")


def check_matching() -> None:
    assert op_name_matches("aten.mm", "aten.mm.default")
    assert op_name_matches("aten.mm", "aten.mm.out")
    assert not op_name_matches("aten.mm.default", "aten.mm.out")
    assert op_name_matches("aten.mm.default", "aten.mm.default")
    assert not op_name_matches("aten.add.Tensor", "aten.add.Scalar")
    assert op_name_matches("aten.add", "aten.add.Tensor")
    assert not op_name_matches("aten.mm", "aten.mul.Tensor")
    assert not op_name_matches("aten.mm.defaul", "aten.mm.default")
    print("matching: PASS")


def check_config(work_dir: Path) -> None:
    assert ProfilerConfig().ops == ()
    assert load_config({}, work_dir).ops == ()
    positional = ProfilerConfig(
        True, Path("out"), "r.xlsx", False, True, False, 3, "optimizer_step",
        None, True,
    )
    assert positional.ops == ()

    assert load_config({ENV_NAME: "aten.mm"}, work_dir).ops == ("aten.mm",)
    assert load_config(
        {ENV_NAME: "aten.mm, aten.index_select.default"}, work_dir
    ).ops == ("aten.mm", "aten.index_select.default")
    assert load_config({ENV_NAME: ""}, work_dir).ops == ()

    yaml_path = work_dir / "ops.yaml"
    environment = {"ATEN_SIZE_PROFILER_CONFIG": str(yaml_path)}
    yaml_path.write_text("ops:\n  - aten.mm\n  - aten.add.Tensor\n", "utf-8")
    assert load_config(environment, work_dir).ops == (
        "aten.mm", "aten.add.Tensor",
    )
    yaml_path.write_text("ops: aten.mm,aten.add.Tensor\n", encoding="utf-8")
    assert load_config(environment, work_dir).ops == (
        "aten.mm", "aten.add.Tensor",
    )
    yaml_path.write_text("ops:\n  - aten.mm\n", encoding="utf-8")
    overridden = load_config({**environment, ENV_NAME: "aten.mul.Tensor"},
                             work_dir)
    assert overridden.ops == ("aten.mul.Tensor",)

    yaml_path.write_text("ops:\n  - mm\n", encoding="utf-8")
    for source in (environment, {ENV_NAME: "mm"}):
        try:
            load_config(source, work_dir)
        except ValueError as error:
            assert "ops" in str(error), error
        else:
            raise AssertionError(f"accepted invalid ops via {source}")
    print("config: PASS")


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


def _run_model(device: torch.device, **mode_options) -> AtenSizeMode:
    torch.manual_seed(2026)
    matrix = torch.randn(4, 6, device=device)
    vector = torch.randn(6, device=device)
    with AtenSizeMode(**mode_options) as mode:
        torch.mm(matrix, matrix.t())
        torch.add(matrix, vector)
        torch.relu(matrix)
        torch.mm(matrix, matrix.t())
        torch.mul(matrix, matrix)
    return mode


def check_collection(work_dir: Path) -> None:
    for device in _devices():
        default = _run_model(device)
        empty = _run_model(device, ops=[])
        mm = _run_model(device, ops=["aten.mm"])
        relu = _run_model(device, ops=["aten.relu.default"])
        add = _run_model(device, ops=["aten.add.Tensor", "aten.mul"])
        expected_default = [
            "aten.t.default", "aten.mm.default", "aten.add.Tensor",
            "aten.relu.default", "aten.t.default", "aten.mm.default",
            "aten.mul.Tensor",
        ]
        assert [call.op_name for call in default.calls] == expected_default
        assert [call.op_name for call in empty.calls] == expected_default
        # Operator-level entries keep every overload, in dispatch order.
        assert [call.op_name for call in mm.calls] == [
            "aten.mm.default", "aten.mm.default",
        ]
        assert [call.op_name for call in relu.calls] == ["aten.relu.default"]
        # Overload entries match exactly; operator entries match all overloads.
        assert [call.op_name for call in add.calls] == [
            "aten.add.Tensor", "aten.mul.Tensor",
        ]
        # Filtering does not change the per-call data of kept operators.
        by_name = {call.op_name: call for call in default.calls}
        assert mm.calls[0].inputs == by_name["aten.mm.default"].inputs
        assert mm.calls[0].scalar_args == by_name["aten.mm.default"].scalar_args
        # matched/unmatched bookkeeping
        assert mm.matched_ops == {"aten.mm"}
        assert mm.unmatched_ops == []
        assert add.matched_ops == {"aten.add.Tensor", "aten.mul"}
        assert add.unmatched_ops == []
        typo = _run_model(device, ops=["aten.mm.defaul", "aten.add"])
        assert [call.op_name for call in typo.calls] == ["aten.add.Tensor"]
        assert typo.matched_ops == {"aten.add"}
        assert typo.unmatched_ops == ["aten.mm.defaul"]
        # Aggregates only contain selected operators.
        assert set(mm.aggregates) == {"aten.mm.default"}
        assert mm.aggregates["aten.mm.default"].call_count == 2
        # Calls that never ran also count as unmatched, without a warning
        # crash: the warning is only raised by the runtime, not the mode.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            never = _run_model(device, ops=["aten.convolution.default"])
        assert never.calls == []
        assert never.unmatched_ops == ["aten.convolution.default"]

        # Export keeps the same five sheets; ops metadata comes from the
        # runtime (checked in check_auto_enable), not the low-level exporter.
        report = _read(export_collector(
            mm.collector, work_dir / f"{device.type}_mm.xlsx",
        ))
        assert {
            row["op_name"] for row in _records(report, "detail")
        } == {"aten.mm.default"}
        assert len(_records(report, "detail")) == 2
        off_report = _read(export_collector(
            default.collector, work_dir / f"{device.type}_default.xlsx",
        ))
        assert len(_records(off_report, "detail")) == len(expected_default)
    print("collection: PASS")


def check_mode_api() -> None:
    # _is_selected caches per op_name; the cache must not leak between modes.
    first = AtenSizeMode(ops=["aten.mm"])
    second = AtenSizeMode()
    assert not first._is_selected("aten.add.Tensor")
    assert second._is_selected("aten.add.Tensor")
    for device in _devices():
        matrix = torch.randn(2, 2, device=device)
        with first:
            torch.add(matrix, matrix)
            torch.mm(matrix, matrix)
        with second:
            torch.add(matrix, matrix)
    per_device = len(_devices())
    assert [call.op_name for call in first.calls] == ["aten.mm.default"] * (
        per_device
    )
    assert [call.op_name for call in second.calls] == ["aten.add.Tensor"] * (
        per_device
    )
    print("mode api: PASS")
    del first
    del second


AUTO_SOURCE = """
import warnings
import torch

device = torch.device({device!r})
matrix = torch.randn(4, 6, device=device)
torch.mm(matrix, matrix.t())
torch.relu(matrix)

import aten_size_profiler as profiler

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    for _ in range(2):
        torch.mm(matrix, matrix.t())
        torch.relu(matrix)
    path = profiler.stop_profiler()
print("OUTPUT", path)
print("WARNINGS", [str(item.message) for item in caught])
"""


def _run_auto(
    name: str,
    work_dir: Path,
    device: str,
    **environment_updates: str,
) -> tuple[dict[str, list[list]], list[str]]:
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("ATEN_SIZE_PROFILER_")
    }
    environment.update(
        PYTHONPATH=str(ROOT),
        ATEN_SIZE_PROFILER_OUTPUT_DIR=str(work_dir),
        ATEN_SIZE_PROFILER_OUTPUT_FILENAME=f"{name}.xlsx",
    )
    environment.update(environment_updates)
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(AUTO_SOURCE.format(device=device))],
        cwd=work_dir,
        env=environment,
        text=True,
        capture_output=True,
        timeout=240,
    )
    assert result.returncode == 0, (
        f"{name} failed with code {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    warnings_line = [
        line for line in result.stdout.splitlines()
        if line.startswith("WARNINGS ")
    ]
    assert len(warnings_line) == 1, result.stdout
    warnings_seen = eval(warnings_line[0].removeprefix("WARNINGS "))
    return _read(work_dir / f"{name}.xlsx"), warnings_seen


def check_auto_enable(work_dir: Path) -> None:
    for device in _devices():
        # Unset: every op is still recorded; no filter warnings appear.
        report, warnings_seen = _run_auto(
            f"auto_none_{device.type}", work_dir, device.type,
        )
        ops_recorded = [
            row["op_name"] for row in _records(report, "detail")
        ]
        assert ops_recorded == [
            "aten.t.default", "aten.mm.default", "aten.relu.default",
        ] * 2, ops_recorded
        assert _metadata(report)["ops"] == "[]"
        assert _metadata(report)["unmatched_ops"] == "[]"
        assert not [
            message for message in warnings_seen
            if "never matched" in message
        ], warnings_seen

        report, warnings_seen = _run_auto(
            f"auto_mm_{device.type}", work_dir, device.type,
            **{ENV_NAME: "aten.mm.default"},
        )
        assert [
            row["op_name"] for row in _records(report, "detail")
        ] == ["aten.mm.default", "aten.mm.default"]
        metadata = _metadata(report)
        assert metadata["ops"] == '["aten.mm.default"]', metadata["ops"]
        assert metadata["unmatched_ops"] == "[]"
        assert not warnings_seen, warnings_seen

        # A typo is harmless at run time but must surface both ways.
        report, warnings_seen = _run_auto(
            f"auto_typo_{device.type}", work_dir, device.type,
            **{ENV_NAME: "aten.mm.defaul,aten.relu"},
        )
        assert [
            row["op_name"] for row in _records(report, "detail")
        ] == ["aten.relu.default", "aten.relu.default"]
        metadata = _metadata(report)
        assert metadata["ops"] == '["aten.mm.defaul", "aten.relu"]', (
            metadata["ops"]
        )
        assert metadata["unmatched_ops"] == '["aten.mm.defaul"]'
        matched = [
            message for message in warnings_seen
            if "never matched" in message
        ]
        assert len(matched) == 1, warnings_seen
        assert "aten.mm.defaul" in matched[0].replace("\n", " ")
        assert "aten.relu" not in matched[0].split("aten.mm.defaul")[1], (
            warnings_seen
        )
    print("auto enable: PASS")


def run() -> None:
    with tempfile.TemporaryDirectory(prefix="aten-ops-filter-") as path:
        work_dir = Path(path)
        check_parse()
        check_matching()
        check_config(work_dir)
        check_collection(work_dir)
        check_mode_api()
        check_auto_enable(work_dir)
    print("OPS FILTER TEST PASS")


if __name__ == "__main__":
    run()
