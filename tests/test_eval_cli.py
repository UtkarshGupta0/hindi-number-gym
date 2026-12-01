import importlib.util
import os
import sys

import pytest

_PATH = os.path.join(os.path.dirname(__file__), "..", "eval", "run_eval.py")
_spec = importlib.util.spec_from_file_location("run_eval", _PATH)
run_eval = importlib.util.module_from_spec(_spec)
sys.modules["run_eval"] = run_eval  # @dataclass looks its module up here
_spec.loader.exec_module(run_eval)


def test_missing_adapter_fails_before_model_load(tmp_path, capsys):
    with pytest.raises(SystemExit):
        run_eval.parse_args(["--models", "m", "--adapter", str(tmp_path / "adapter")])
    assert "adapter_config.json" in capsys.readouterr().err


def test_existing_adapter_dir_accepted(tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}")
    assert run_eval.parse_args(["--models", "m", "--adapter", str(tmp_path)]).adapter == str(tmp_path)
