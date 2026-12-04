"""The NumPy self-check (fluxnet_helpers.numpy_check) passes on a sound NumPy and catches a build that is right
on small arrays but wrong on large ones, as NumPy 2.2.6 compiled for Python 3.14 was (water density
-8e12 kg m-3 from about 100 000 elements on)."""
import subprocess
import sys

import numpy as np
import pytest

from fluxnet_helpers import numpy_check as nc

_ORIGINAL_CASES = nc._cases()


def test_sound_numpy_passes():
    assert nc.numpy_problems() == []
    assert nc.check_numpy() is True


def _broken_from(n_ok):
    """A case that is correct for the first n_ok elements and garbage afterwards."""
    name, good, ref = _ORIGINAL_CASES[3]                         # the water-density polynomial

    def vec(x):
        out = good(x)
        out[n_ok:] = -8363074599174.15
        return out
    return (name, vec, ref)


def test_large_array_failure_is_caught(monkeypatch):
    monkeypatch.setattr(nc, "_cases", lambda: [_broken_from(100_000)])
    problems = nc.numpy_problems()
    assert problems and "water density" in problems[0] and "-8363074599174" in problems[0]
    with pytest.raises(nc.BrokenNumpyError, match="WRONG results on large arrays"):
        nc.check_numpy()
    with pytest.warns(RuntimeWarning, match="WRONG results"):
        assert nc.check_numpy(raise_error=False) is False


def test_skip_variable_turns_the_error_into_a_warning(monkeypatch):
    monkeypatch.setattr(nc, "_cases", lambda: [_broken_from(1000)])
    monkeypatch.setenv("FLUXNET_HELPERS_SKIP_NUMPY_CHECK", "1")
    with pytest.warns(RuntimeWarning):
        nc.check_on_import()
    monkeypatch.delenv("FLUXNET_HELPERS_SKIP_NUMPY_CHECK")
    with pytest.raises(nc.BrokenNumpyError):
        nc.check_on_import()


def test_standalone_script_exit_status():
    r = subprocess.run([sys.executable, nc.__file__], capture_output=True, text=True)
    assert r.returncode == 0 and "OK" in r.stdout
