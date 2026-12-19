import pytest

from hpcmon.parsers import (
    GromacsParser,
    LammpsParser,
    VaspParser,
    classify,
    detect_parser,
    parse_text,
    read_new_lines,
)

LAMMPS_SAMPLE = """LAMMPS (2 Aug 2023 - Update 1)
  using 32 OpenMP threads
Step Temp E_pair E_mol TotEng Press
       0   300.000000    -6.150000    0.000000    -6.030000       1.200000
     500   301.250000    -6.148000    0.000000    -6.028000       1.180000
    1000   302.500000    -6.146000    0.000000    -6.026000       1.160000
Loop time of 42.500 on 32 procs for 1000 steps
WARNING: Inconsistent image flags (src/domain.cpp:1055)
"""

GROMACS_SAMPLE = """GROMACS version:    2023.3
Input Parameters:
   nsteps               = 5000
Step           Time
       0        0.000
    1000        2.000
    2000        4.000
Performance:       120.5     ns/day
"""

VASP_SAMPLE = """ vasp.6.4.2 05Apr23
 POSCAR: gan.vasp
 NIONS =   192
----------------------------------------
    Iteration    1(   1)
----------------------------------------
    free  energy   TOTEN  =       -412.834521 eV
    reached required accuracy - stopping structural energy minimisation
"""


def test_detect_formats():
    assert detect_parser(LAMMPS_SAMPLE.splitlines()).name == "lammps"
    assert detect_parser(GROMACS_SAMPLE.splitlines()).name == "gromacs"
    assert detect_parser(VASP_SAMPLE.splitlines()).name == "vasp"
    assert detect_parser(["just some text", "progress 12%"]).name == "generic"


def test_lammps_metrics_and_progress():
    outcome = parse_text(LAMMPS_SAMPLE, total_steps=2000)
    assert outcome.fmt == "lammps"
    assert outcome.metrics["step"] == 1000
    assert outcome.metrics["temp"] == pytest.approx(302.5)
    assert outcome.metrics["loop_time_s"] == pytest.approx(42.5)
    assert outcome.progress == pytest.approx(0.5)


def test_lammps_parses_run_target_without_hint():
    outcome = parse_text("LAMMPS (2023)\nStep Temp E_pair E_mol TotEng Press\nrun 4000\n"
                         "     400   300.0 -6.1 0.0 -6.0 1.0\n")
    assert outcome.progress == pytest.approx(0.1)


def test_gromacs_performance():
    outcome = parse_text(GROMACS_SAMPLE, total_steps=5000)
    assert outcome.fmt == "gromacs"
    assert outcome.metrics["perf_ns_day"] == pytest.approx(120.5)
    assert outcome.metrics["step"] == 2000
    assert outcome.progress == pytest.approx(0.4)


def test_vasp_energy_and_convergence():
    outcome = parse_text(VASP_SAMPLE, total_steps=30)
    assert outcome.fmt == "vasp"
    assert outcome.metrics["toteng_ev"] == pytest.approx(-412.834521)
    assert outcome.metrics["ionic_step"] == 1
    assert outcome.metrics["converged"] == 1.0


def test_generic_progress_and_key_values():
    outcome = parse_text("[INFO] step 120/500 | 24.0% complete | loss=0.7340 | lr=0.0001")
    assert outcome.fmt == "generic"
    assert outcome.progress == pytest.approx(0.24)
    assert outcome.metrics["loss"] == pytest.approx(0.734)
    assert outcome.metrics["lr"] == pytest.approx(0.0001)


@pytest.mark.parametrize(
    "line,severity",
    [
        ("Fatal error: out of memory", "fatal"),
        ("ERROR: CUDA error: an illegal memory access", "fatal"),
        ("error: solver failed to converge", "error"),
        ("WARNING: inconsistent image flags", "warning"),
        ("completed with 0 errors", "info"),
        ("error estimate is below threshold", "info"),
        ("iteration 4 converged", "info"),
    ],
)
def test_severity_classification(line, severity):
    assert classify(line) == severity


def test_read_new_lines_handles_partial_lines(tmp_path):
    path = tmp_path / "job.log"
    path.write_text("line one\nline two\npartial")
    lines, offset = read_new_lines(path, 0)
    assert lines == ["line one", "line two"]
    assert offset == len("line one\nline two\n")

    lines, offset = read_new_lines(path, offset)
    assert lines == []

    with open(path, "a") as handle:
        handle.write(" done\nnext\n")
    lines, offset = read_new_lines(path, offset)
    assert lines == ["partial done", "next"]
    assert offset == path.stat().st_size


def test_read_new_lines_resets_on_truncation(tmp_path):
    path = tmp_path / "job.log"
    path.write_text("first run\nsecond\n")
    _, offset = read_new_lines(path, 0)
    path.write_text("rotated\n")
    lines, new_offset = read_new_lines(path, offset)
    assert lines == ["rotated"]
    assert new_offset == len("rotated\n")


def test_parser_classes_are_stateless():
    parser = LammpsParser()
    first = parser.parse(LAMMPS_SAMPLE.splitlines(), 1, 2000)
    second = parser.parse(LAMMPS_SAMPLE.splitlines(), 1, 2000)
    assert first.metrics == second.metrics
    assert isinstance(GromacsParser(), GromacsParser)
    assert isinstance(VaspParser(), VaspParser)
