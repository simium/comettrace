import pytest
from comettrace.cli import main


def test_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "Known comet" in capsys.readouterr().out
