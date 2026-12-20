"""The deprecated surface says so (3.3).

Flags and config keys that no longer do anything still parse, so an old
script or a habit does not die on an argparse exit 2 -- but they must not
be consumed in silence.  One helper prints one wording, once per run, with
a pointer at whatever replaced the thing.
"""

import pytest

from onit.cli import _DEPRECATION_WARNED, _warn_deprecated

# Resolving a config without a key leaves ONIT_DISABLE_WEB_SEARCH /
# ONIT_DISABLE_WEATHER in the process environment, and every stdio server
# spawned afterwards inherits them — the net-profile test in
# test_multiuser_isolation.py is exactly such a spawn. Same snapshot as
# test_cli.py's fixture, for the same reason.
_TOOL_DISABLE_VARS = ("ONIT_DISABLE_WEB_SEARCH", "ONIT_DISABLE_WEATHER")


@pytest.fixture(autouse=True)
def _restore_tool_disable_vars():
    import os

    saved = {var: os.environ.get(var) for var in _TOOL_DISABLE_VARS}
    yield
    for var, value in saved.items():
        if value is None:
            os.environ.pop(var, None)
        else:
            os.environ[var] = value


@pytest.fixture(autouse=True)
def _fresh_warned():
    _DEPRECATION_WARNED.clear()
    yield
    _DEPRECATION_WARNED.clear()


def test_the_warning_names_the_replacement(capsys):
    _warn_deprecated("sessions --tag")
    err = capsys.readouterr().err
    assert "sessions --tag is deprecated" in err
    assert "--rename" in err


def test_one_warning_per_run_even_when_the_flag_repeats(capsys):
    _warn_deprecated("--session-limit")
    _warn_deprecated("--session-limit")
    err = capsys.readouterr().err
    assert err.count("is deprecated") == 1


def test_a_warning_without_a_replacement_still_says_something(capsys):
    _warn_deprecated("config a2a:")
    err = capsys.readouterr().err
    assert "config a2a:" in err
    assert "removed" in err


class TestHiddenFlagsWarn:
    """The hidden spellings parse; the run must say they did nothing."""

    def _main_stderr(self, monkeypatch, argv):
        import io
        import contextlib
        from onit import cli

        buf = io.StringIO()
        monkeypatch.setattr("sys.argv", ["onit"] + argv)
        with contextlib.redirect_stderr(buf), pytest.raises(SystemExit):
            with contextlib.redirect_stdout(buf):
                cli.main()
        return buf.getvalue()

    def test_sessions_limit_warns(self, monkeypatch, capsys):
        from onit import cli

        monkeypatch.setattr("sys.argv", ["onit", "sessions", "--limit", "3"])
        cli.main()  # a clean listing returns, it does not exit
        err = capsys.readouterr().err
        assert "sessions --limit is deprecated" in err

    def test_rename_limit_warns(self, monkeypatch, capsys):
        from onit import cli

        monkeypatch.setattr(
            "sys.argv", ["onit", "rename", "some-session", "new-name", "--session-limit", "2"]
        )
        with pytest.raises(SystemExit):
            cli.main()
        err = capsys.readouterr().err
        assert "--session-limit is deprecated" in err

    def test_a_clean_invocation_warns_nothing(self, monkeypatch, capsys):
        from onit import cli

        monkeypatch.setattr("sys.argv", ["onit", "sessions"])
        cli.main()
        err = capsys.readouterr().err
        assert "deprecated" not in err


class TestLegacyConfigKeysWarn:
    """Config keys from before 0.1.5 are read nowhere; they must say so."""

    def _resolve(self, tmp_path, monkeypatch, cfg):
        import yaml

        from onit import setup as setup_mod
        from onit.cli import _build_parser, _parse_and_resolve_config

        monkeypatch.setattr(setup_mod, "get_secret", lambda key: None)
        monkeypatch.setattr(setup_mod, "CONFIG_PATH", str(tmp_path / "no-setup.yaml"))
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(cfg))
        args = _build_parser().parse_args(["--config", str(path)])
        return _parse_and_resolve_config(args)

    def test_host2_pair_warns(self, tmp_path, monkeypatch, capsys):
        self._resolve(
            tmp_path,
            monkeypatch,
            {"serving": {"host": "http://vllm1:8001/v1", "host2": "http://vllm2:8000/v1"}},
        )
        err = capsys.readouterr().err
        assert "serving.host2 is deprecated" in err

    def test_a2a_and_gateway_keys_warn(self, tmp_path, monkeypatch, capsys):
        import pytest

        from onit.cli import _build_parser, _parse_and_resolve_config

        import yaml

        from onit import setup as setup_mod

        monkeypatch.setattr(setup_mod, "get_secret", lambda key: None)
        monkeypatch.setattr(setup_mod, "CONFIG_PATH", str(tmp_path / "no-setup.yaml"))
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump({"a2a": {"enabled": True}, "gateway": {"enabled": True}}))
        args = _build_parser().parse_args(["--config", str(path)])
        # The resolver exits on a missing serving host -- but the deprecation
        # scan runs before that check, so the keys have already said their piece.
        with pytest.raises(SystemExit):
            _parse_and_resolve_config(args)
        err = capsys.readouterr().err
        assert "config a2a:" in err
        assert "config gateway:" in err

    def test_a_clean_config_warns_nothing(self, tmp_path, monkeypatch, capsys):
        self._resolve(tmp_path, monkeypatch, {"serving": {"host": "http://h:1/v1"}})
        err = capsys.readouterr().err
        assert "deprecated" not in err
