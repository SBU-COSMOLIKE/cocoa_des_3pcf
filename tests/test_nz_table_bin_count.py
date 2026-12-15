"""Check that the n(z) readers refuse a table of another bin count.

The stored source and lens n(z) tables hold one row per bin plus the
redshift row. Declaring a new bin count (init_source_sample_size,
init_lens_sample_size) without installing a matching table must stop the
readers zdistr_histo_n and pf_histo_n: with more bins they would read past
the allocation, with fewer they would read the wrong rows. The refusal
ends the process, so each case runs in a child interpreter. The readers
are plain exported C functions, called through ctypes.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_nz_table_bin_count.py
"""

import sys

from pathlib import Path
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[3] / "external_modules/code/cosmolike_core"),
)
from shared_test_units.worker_process import run_worker
import pytest


PROGRAM = """
import shared_test_units.worker_process
import ctypes
import numpy as np
import cosmolike_des_3pcf_interface as compiled

library = ctypes.CDLL(compiled.__file__)
reader = getattr(library, {reader!r})
reader.restype = ctypes.c_double
reader.argtypes = [ctypes.c_double, ctypes.c_int]
z = np.linspace(0.01, 2.0, 60)
table = np.ascontiguousarray(np.column_stack(
    [z] + [np.exp(-((z - 0.3 * (index + 1)) / 0.2)**2) for index in range(3)]))
size = getattr(compiled, {size!r})
install = getattr(compiled, {install!r})

compiled.initial_setup()
size(Ntomo=3)
install(nofz=table)
# flush: the native refusal ends the process without flushing Python.
print("matched", reader(0.5, 0), flush=True)
size(Ntomo={later})
print("read", reader(0.5, 0), flush=True)
"""

# For each sample: the exported C reader of the stored table, the function
# that declares the bin count, and the function that installs the table.
SAMPLES = {
    "source": (
        "zdistr_histo_n",
        "init_source_sample_size",
        "set_source_sample",
    ),
    "lens": (
        "pf_histo_n",
        "init_lens_sample_size",
        "set_lens_sample",
    ),
}


@pytest.mark.parametrize("sample", ["source", "lens"])
@pytest.mark.parametrize("later", [2, 4])
def test_reader_refuses_a_declared_count_without_its_table(
    sample,  # sample type selecting the reader and corresponding bin-count setter
    later,  # source or lens bin count declared after table installation
):
    """A 3-bin table read after declaring another count is refused."""
    (
        reader,
        size,
        install,
    ) = SAMPLES[sample]
    program = PROGRAM.format(
        reader=reader,
        size=size,
        install=install,
        later=later,
    )
    result = run_worker(
        args=[
            sys.executable,
            "-B",
            "-c",
            program,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    output = result.stdout + result.stderr
    assert "matched" in output, output
    assert 0 != result.returncode, output
    assert "read " not in output, output
    expected = f"{sample} n(z) table was installed for 3 bins but {later} are declared"
    assert expected in output, output
