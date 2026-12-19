"""Incremental log parsers for common HPC simulation codes.

Parsers are stateless: the collector feeds new line chunks and keeps the
resulting metrics/progress. Format detection scores a sample of lines so a
log can be recognised without user configuration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import re
from typing import Sequence

FLOAT = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?"

_FATAL_RE = re.compile(
    r"\b(fatal(?: error)?|abort(?:ed|ing)?|segmentation fault|out of memory|"
    r"oom[- ]?kill(?:ed)?|cuda error|mpi_abort|core dumped|nan detected)\b",
    re.I,
)
_ERROR_RE = re.compile(r"\b(error|failed|failure|exception|diverged|unstable)\b", re.I)
_WARN_RE = re.compile(
    r"\b(warn(?:ing)?|deprecated|retry(?:ing)?|inconsistent|low memory|"
    r"clipping|limit exceeded)\b",
    re.I,
)
_BENIGN_RE = re.compile(
    r"\b(no (?:errors?|warnings?)|error estimate|error bars?|0 errors?)\b", re.I
)

SEVERITIES = ("info", "warning", "error", "fatal")


def classify(text: str) -> str:
    """Classify a single log line into a severity bucket."""
    if _BENIGN_RE.search(text):
        return "info"
    if _FATAL_RE.search(text):
        return "fatal"
    if _ERROR_RE.search(text):
        return "error"
    if _WARN_RE.search(text):
        return "warning"
    return "info"


@dataclass(slots=True)
class LogRecord:
    line_no: int
    text: str
    severity: str = "info"
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class ParseOutcome:
    fmt: str
    records: list[LogRecord]
    metrics: dict[str, float]
    progress: float | None = None


class LogParser:
    name = "generic"
    label = "Generic"

    def score(self, lines: Sequence[str]) -> float:
        return 0.05

    def parse(
        self,
        lines: Sequence[str],
        first_line_no: int = 1,
        total_steps: int | None = None,
    ) -> ParseOutcome:
        raise NotImplementedError


def _as_int(value: float) -> int:
    return int(round(value))


class LammpsParser(LogParser):
    name = "lammps"
    label = "LAMMPS"

    _HEADER = re.compile(r"^\s*Step\s+Temp\s+", re.I)
    _RUN = re.compile(r"^\s*run\s+(\d+)\b", re.I)
    _DEFAULT_COLS = ["step", "temp", "e_pair", "e_mol", "toteng", "press"]
    _ROW = re.compile(rf"^\s*\d+\s+{FLOAT}")

    def score(self, lines: Sequence[str]) -> float:
        head = "\n".join(lines[:80])
        score = 0.0
        if "LAMMPS" in head:
            score += 0.6
        if self._HEADER.search(head):
            score += 0.35
        if "Loop time of" in head:
            score += 0.2
        return min(score, 1.0)

    def parse(self, lines, first_line_no=1, total_steps=None):
        columns: list[str] | None = None
        records: list[LogRecord] = []
        metrics: dict[str, float] = {}
        progress: float | None = None

        for i, raw in enumerate(lines):
            line = raw.rstrip("\n")
            no = first_line_no + i

            if self._HEADER.search(line):
                columns = [c.lower() for c in line.split()]
                records.append(LogRecord(no, line))
                continue

            run_match = self._RUN.match(line)
            if run_match and total_steps is None:
                total_steps = int(run_match.group(1))

            numbers = re.findall(FLOAT, line)
            if self._ROW.match(line) and len(numbers) >= 2:
                values = [float(v) for v in numbers]
                row = dict(zip(columns or self._DEFAULT_COLS, values))
                step = _as_int(values[0])
                row["step"] = step
                metrics.update(row)
                if total_steps:
                    progress = min(1.0, step / total_steps)
                records.append(LogRecord(no, line, classify(line), row))
                continue

            severity = classify(line)
            record_metrics: dict[str, float] = {}
            loop = re.search(rf"Loop time of\s+({FLOAT})", line)
            if loop:
                record_metrics["loop_time_s"] = float(loop.group(1))
                metrics.update(record_metrics)
            records.append(LogRecord(no, line, severity, record_metrics))

        return ParseOutcome(self.name, records, metrics, progress)


class GromacsParser(LogParser):
    name = "gromacs"
    label = "GROMACS"

    _HEADER = re.compile(r"^\s*Step\s+Time\s*$", re.I)
    _ROW = re.compile(rf"^\s*(\d+)\s+({FLOAT})(?:\s+({FLOAT}))?")
    _PERF = re.compile(rf"Performance:\s+({FLOAT})\s+ns/day", re.I)

    def score(self, lines: Sequence[str]) -> float:
        head = "\n".join(lines[:80])
        score = 0.0
        if "GROMACS" in head or "gmx" in head:
            score += 0.55
        if self._HEADER.search(head):
            score += 0.3
        if self._PERF.search(head):
            score += 0.25
        if "Writing checkpoint" in head:
            score += 0.1
        return min(score, 1.0)

    def parse(self, lines, first_line_no=1, total_steps=None):
        records: list[LogRecord] = []
        metrics: dict[str, float] = {}
        progress: float | None = None

        for i, raw in enumerate(lines):
            line = raw.rstrip("\n")
            no = first_line_no + i

            perf = self._PERF.search(line)
            if perf:
                metrics["perf_ns_day"] = float(perf.group(1))
                records.append(LogRecord(no, line, classify(line), {"perf_ns_day": metrics["perf_ns_day"]}))
                continue

            if self._HEADER.search(line):
                records.append(LogRecord(no, line))
                continue

            row = self._ROW.match(line)
            if row:
                step = int(row.group(1))
                time_ps = float(row.group(2))
                metrics["step"] = step
                metrics["time_ps"] = time_ps
                if total_steps:
                    progress = min(1.0, step / total_steps)
                records.append(
                    LogRecord(no, line, classify(line), {"step": step, "time_ps": time_ps})
                )
                continue

            severity = classify(line)
            record_metrics: dict[str, float] = {}
            checkpoint = re.search(r"Writing checkpoint, step\s+(\d+)", line)
            if checkpoint:
                record_metrics["checkpoint_step"] = int(checkpoint.group(1))
                metrics.update(record_metrics)
            records.append(LogRecord(no, line, severity, record_metrics))

        return ParseOutcome(self.name, records, metrics, progress)


class VaspParser(LogParser):
    name = "vasp"
    label = "VASP"

    _TOTEN = re.compile(rf"free\s+energy\s+TOTEN\s*=\s*({FLOAT})", re.I)
    _ITER = re.compile(r"Iteration\s+(\d+)\s*\(\s*(\d+)\s*\)")
    _EDIFF = re.compile(r"reached required accuracy", re.I)

    def score(self, lines: Sequence[str]) -> float:
        head = "\n".join(lines[:80])
        score = 0.0
        if "vasp." in head.lower() or "POSCAR" in head:
            score += 0.55
        if self._TOTEN.search(head):
            score += 0.35
        if self._ITER.search(head):
            score += 0.2
        return min(score, 1.0)

    def parse(self, lines, first_line_no=1, total_steps=None):
        records: list[LogRecord] = []
        metrics: dict[str, float] = {}
        progress: float | None = None

        for i, raw in enumerate(lines):
            line = raw.rstrip("\n")
            no = first_line_no + i
            severity = classify(line)
            record_metrics: dict[str, float] = {}

            toten = self._TOTEN.search(line)
            if toten:
                metrics["toteng_ev"] = float(toten.group(1))
                record_metrics["toteng_ev"] = metrics["toteng_ev"]

            iteration = self._ITER.search(line)
            if iteration:
                ionic = int(iteration.group(2))
                metrics["ionic_step"] = ionic
                record_metrics["ionic_step"] = ionic
                if total_steps:
                    progress = min(1.0, ionic / total_steps)

            if self._EDIFF.search(line):
                metrics["converged"] = 1.0
                record_metrics["converged"] = 1.0

            records.append(LogRecord(no, line, severity, record_metrics))

        return ParseOutcome(self.name, records, metrics, progress)


class GenericParser(LogParser):
    name = "generic"
    label = "Generic"

    _PERCENT = re.compile(rf"({FLOAT})\s*%")
    _STEP = re.compile(rf"\bstep\s+(\d+)\s*(?:/|of)\s*(\d+)", re.I)
    _ITER = re.compile(rf"\biteration\s+(\d+)\s*(?:/|of)\s*(\d+)", re.I)
    _KEYVALS = re.compile(rf"\b([a-zA-Z][\w-]*)\s*=\s*({FLOAT})")

    def parse(self, lines, first_line_no=1, total_steps=None):
        records: list[LogRecord] = []
        metrics: dict[str, float] = {}
        progress: float | None = None

        for i, raw in enumerate(lines):
            line = raw.rstrip("\n")
            no = first_line_no + i
            severity = classify(line)
            record_metrics: dict[str, float] = {}

            step = self._STEP.search(line) or self._ITER.search(line)
            if step:
                current, total = int(step.group(1)), int(step.group(2))
                record_metrics["step"] = current
                metrics["step"] = current
                if total > 0:
                    progress = min(1.0, current / total)

            percent = self._PERCENT.search(line)
            if percent:
                pct = float(percent.group(1))
                record_metrics["percent"] = pct
                metrics["percent"] = pct
                if progress is None:
                    progress = min(1.0, pct / 100.0)

            for key, value in self._KEYVALS.findall(line):
                record_metrics.setdefault(key.lower(), float(value))
            metrics.update(record_metrics)

            records.append(LogRecord(no, line, severity, record_metrics))

        return ParseOutcome(self.name, records, metrics, progress)


PARSERS: list[LogParser] = [LammpsParser(), GromacsParser(), VaspParser(), GenericParser()]
_BY_NAME = {p.name: p for p in PARSERS}


def get_parser(name: str | None) -> LogParser:
    return _BY_NAME.get(name or "", PARSERS[-1])


def detect_parser(lines: Sequence[str]) -> LogParser:
    """Return the highest-scoring parser, falling back to the generic one."""
    best = PARSERS[-1]
    best_score = 0.0
    for parser in PARSERS:
        score = parser.score(lines)
        if score > best_score:
            best, best_score = parser, score
    return best


def parse_text(text: str, total_steps: int | None = None) -> ParseOutcome:
    """Convenience helper used by tests and sample tooling."""
    lines = text.splitlines()
    parser = detect_parser(lines[:80])
    return parser.parse(lines, 1, total_steps)


def read_new_lines(
    path: str | os.PathLike[str], offset: int, max_bytes: int = 262_144
) -> tuple[list[str], int]:
    """Read complete lines appended after ``offset``.

    Partial trailing lines are left for the next call; a shrunken file is
    treated as rotated and read from the beginning.
    """
    try:
        size = os.path.getsize(path)
    except OSError:
        return [], offset
    if offset > size:
        offset = 0
    with open(path, "rb") as handle:
        handle.seek(offset)
        chunk = handle.read(max_bytes)
    if not chunk:
        return [], offset
    cut = chunk.rfind(b"\n")
    if cut < 0:
        return [], offset
    data = chunk[: cut + 1]
    return data.decode("utf-8", "replace").splitlines(), offset + len(data)
