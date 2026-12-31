"""Tests for onit/setup.py — setup wizard settings and provider sanity notes."""

import os
import sys
import sysconfig

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from onit import setup as setup_mod
from onit.setup import SETTINGS, _provider_notes


def _patch_secrets(monkeypatch, present: set[str]):
    """Make get_secret return a value only for the given keyring keys."""
    monkeypatch.setattr(setup_mod, "get_secret", lambda key: "dummy" if key in present else None)


class TestSettingsSchema:
    def test_model_settings_present(self):
        paths = [dotpath for dotpath, _, _ in SETTINGS]
        for expected in ("serving.host", "serving.model", "serving.load_balancer"):
            assert expected in paths

    def test_model_settings_are_optional(self):
        defaults = {dotpath: default for dotpath, _, default in SETTINGS}
        assert defaults["serving.model"] == ""


class TestProviderNotes:
    def test_vllm_host_no_notes(self, monkeypatch):
        _patch_secrets(monkeypatch, set())
        config = {"serving": {"host": "http://localhost:8000/v1"}}
        assert _provider_notes(config) == []

    def test_ollama_host_missing_key_and_model(self, monkeypatch):
        _patch_secrets(monkeypatch, set())
        config = {"serving": {"host": "https://ollama.com"}}
        notes = _provider_notes(config)
        assert any("Ollama cloud endpoint but no API key" in n for n in notes)
        assert any("first model available" in n for n in notes)

    def test_ollama_host_with_key_and_model_is_clean(self, monkeypatch):
        _patch_secrets(monkeypatch, {"ollama_api_key"})
        config = {"serving": {"host": "https://ollama.com", "model": "glm-5.1:cloud"}}
        assert _provider_notes(config) == []

    def test_openrouter_missing_key_and_model(self, monkeypatch):
        _patch_secrets(monkeypatch, set())
        config = {"serving": {"host": "https://openrouter.ai/api/v1"}}
        notes = _provider_notes(config)
        assert any("OpenRouter endpoint but no" in n for n in notes)
        assert any("explicit model name" in n for n in notes)

    def test_openai_missing_key_and_model(self, monkeypatch):
        _patch_secrets(monkeypatch, set())
        config = {"serving": {"host": "https://api.openai.com/v1"}}
        notes = _provider_notes(config)
        assert any("OpenAI endpoint but no" in n for n in notes)
        assert any("explicit model name" in n for n in notes)
        assert any("gpt-4o" in n for n in notes)

    def test_openrouter_endpoint_with_host_key(self, monkeypatch):
        """A legacy host_key still satisfies an OpenRouter endpoint in the
        plain serving.host shape."""
        _patch_secrets(monkeypatch, {"host_key"})
        config = {
            "serving": {"host": "https://openrouter.ai/api/v1", "model": "google/gemini-2.5-pro"}
        }
        assert _provider_notes(config) == []

    def test_ollama_host_without_model_checked(self, monkeypatch):
        _patch_secrets(monkeypatch, {"ollama_api_key"})
        config = {"serving": {"host": "https://ollama.com"}}
        notes = _provider_notes(config)
        assert len(notes) == 1
        assert "serving.model" in notes[0]

    def test_empty_config_no_notes(self, monkeypatch):
        _patch_secrets(monkeypatch, set())
        assert _provider_notes({}) == []

    def test_endpoints_list_entries_checked(self, monkeypatch):
        _patch_secrets(monkeypatch, set())
        config = {
            "serving": {
                "endpoints": [
                    {"name": "gpu-a", "host": "http://gpu-a:8000/v1", "priority": 1},
                    {"name": "cloud", "host": "https://ollama.com", "priority": 2},
                ]
            }
        }
        notes = _provider_notes(config)
        assert any("Ollama cloud endpoint but no API key" in n and "cloud" in n for n in notes)
        assert not any("gpu-a" in n for n in notes)

    def test_endpoints_list_supersedes_host_pair(self, monkeypatch):
        """A stale serving.host is ignored once an endpoints list exists."""
        _patch_secrets(monkeypatch, set())
        config = {
            "serving": {
                "host": "https://openrouter.ai/api/v1",
                "endpoints": [{"host": "http://gpu:8000/v1"}],
            }
        }
        assert _provider_notes(config) == []


class TestEndpointList:
    def test_returns_empty_when_unset(self):
        assert setup_mod._endpoint_list({}) == []
        assert setup_mod._endpoint_list({"serving": {"endpoints": "nope"}}) == []

    def test_url_strings_normalized_to_dicts(self):
        got = setup_mod._endpoint_list({"serving": {"endpoints": ["http://gpu:8000/v1"]}})
        assert got == [{"host": "http://gpu:8000/v1"}]

    def test_entries_without_host_dropped(self):
        got = setup_mod._endpoint_list(
            {"serving": {"endpoints": [{"model": "x"}, 42, {"host": "http://gpu:8000/v1"}]}}
        )
        assert [e["host"] for e in got] == ["http://gpu:8000/v1"]

    def test_priority_defaults_to_zero(self):
        assert setup_mod._entry_priority({}) == 0
        assert setup_mod._entry_priority({"priority": "high"}) == 0
        assert setup_mod._entry_priority({"priority": "2"}) == 2

    def test_host_settings_are_the_ones_superseded(self):
        assert setup_mod._HOST_SETTINGS <= {p for p, _, _ in SETTINGS}


class TestSectionGrouping:
    """Model-serving config is asked for together, apart from integrations."""

    def test_sections_partition_the_secrets(self):
        assert setup_mod.LEGACY_SERVING_SECRETS + setup_mod.INTEGRATION_SECRETS == setup_mod.SECRETS

    def test_only_superseded_keys_remain_in_the_serving_section(self):
        """An endpoint's key is stored per endpoint now; what is left here is
        read for backwards compatibility and never written."""
        keys = {k for k, _, _ in setup_mod.LEGACY_SERVING_SECRETS}
        assert keys == {"host_key", "openai_api_key", "vllm_api_key"}

    def test_the_ollama_key_stayed_prompted(self):
        """It gates the web search tool as well as Ollama endpoints, so it is
        not a serving credential the endpoint keys can absorb."""
        keys = {k for k, _, _ in setup_mod.INTEGRATION_SECRETS}
        assert "ollama_api_key" in keys

    def test_unrelated_keys_are_not_in_the_serving_section(self):
        keys = {k for k, _, _ in setup_mod.LEGACY_SERVING_SECRETS}
        for unrelated in (
            "openweathermap_api_key",
            "web_google_client_id",
            "github_token",
            "huggingface_token",
        ):
            assert unrelated not in keys

    def test_sections_partition_the_settings(self):
        assert (
            setup_mod.HOST_SETTINGS + setup_mod.SERVING_SETTINGS + setup_mod.GENERAL_SETTINGS
            == SETTINGS
        )

    def test_host_settings_are_not_prompted_individually(self):
        """The endpoint editor owns them, so no section prompts for them."""
        prompted = {p for p, _, _ in setup_mod.SERVING_SETTINGS + setup_mod.GENERAL_SETTINGS}
        assert prompted.isdisjoint(setup_mod._HOST_SETTINGS)


def _fake_keystore(monkeypatch, initial=None):
    """Replace the OS keychain with a dict, and hand it back.

    The endpoint editor reads and writes real secrets now; without this the
    tests would prompt the developer's login keychain and leave entries behind
    in it.
    """
    store = dict(initial or {})
    monkeypatch.setattr(setup_mod, "get_secret", lambda k: store.get(k))
    monkeypatch.setattr(setup_mod, "store_secret", lambda k, v: store.__setitem__(k, v))
    monkeypatch.setattr(setup_mod, "delete_secret", lambda k: store.pop(k, None))
    return store


def _drive_editor(config, script, keys=()):
    """Run _edit_endpoints against a scripted stdin, return the new config.

    ``script`` answers input(); ``keys`` answers the API key prompts, which
    read through getpass and so need a channel of their own. An unscripted key
    prompt answers blank, which keeps whatever is stored.
    """
    import builtins

    it, key_it = iter(script), iter(keys)
    original_input, original_getpass = builtins.input, setup_mod.getpass.getpass
    builtins.input = lambda prompt="": next(it, "")
    setup_mod.getpass.getpass = lambda prompt="": next(key_it, "")
    try:
        setup_mod._edit_endpoints(config)
    finally:
        builtins.input = original_input
        setup_mod.getpass.getpass = original_getpass
    return config


class TestEndpointKeys:
    """A key belongs to an endpoint, not to a provider: two vLLM servers with
    different keys could not be told apart by ``vllm_api_key`` alone."""

    @pytest.fixture(autouse=True)
    def _no_keychain(self, monkeypatch):
        self.store = _fake_keystore(monkeypatch)
        for var in (
            "OPENROUTER_API_KEY",
            "OPENAI_API_KEY",
            "OLLAMA_API_KEY",
            "VLLM_API_KEY",
            "ONIT_HOST2_KEY",
        ):
            monkeypatch.delenv(var, raising=False)

    def test_a_key_is_addressed_by_its_url(self):
        setup_mod.store_endpoint_key("http://a:8000/v1", "sk-a")
        setup_mod.store_endpoint_key("http://b:8000/v1", "sk-b")
        assert setup_mod.get_endpoint_key("http://a:8000/v1") == "sk-a"
        assert setup_mod.get_endpoint_key("http://b:8000/v1") == "sk-b"

    def test_a_trailing_slash_is_the_same_endpoint(self):
        setup_mod.store_endpoint_key("http://a:8000/v1", "sk-a")
        assert setup_mod.get_endpoint_key("http://a:8000/v1/") == "sk-a"

    def test_deleting_a_key_leaves_the_others(self):
        setup_mod.store_endpoint_key("http://a:8000/v1", "sk-a")
        setup_mod.store_endpoint_key("http://b:8000/v1", "sk-b")
        setup_mod.delete_endpoint_key("http://a:8000/v1")
        assert setup_mod.get_endpoint_key("http://a:8000/v1") is None
        assert setup_mod.get_endpoint_key("http://b:8000/v1") == "sk-b"

    def test_an_env_var_overrides_the_keychain(self, monkeypatch):
        setup_mod.store_endpoint_key("http://a:8000/v1", "sk-stored")
        monkeypatch.setenv(setup_mod.endpoint_env_var("http://a:8000/v1"), "sk-env")
        assert setup_mod.get_endpoint_key("http://a:8000/v1") == "sk-env"

    def test_the_env_var_name_is_derived_from_the_url(self):
        assert (
            setup_mod.endpoint_env_var("http://gpu-2:8000/v1")
            == "ONIT_ENDPOINT_KEY_HTTP_GPU_2_8000_V1"
        )

    def test_a_key_follows_its_endpoint_to_a_new_url(self):
        """Editing the host would otherwise strand the key at the old address
        and leave the endpoint quietly unauthenticated."""
        setup_mod.store_endpoint_key("http://old:8000/v1", "sk-a")
        setup_mod.move_endpoint_key("http://old:8000/v1", "http://new:8000/v1")
        assert setup_mod.get_endpoint_key("http://new:8000/v1") == "sk-a"
        assert setup_mod.get_endpoint_key("http://old:8000/v1") is None

    def test_moving_to_the_same_url_is_a_no_op(self):
        setup_mod.store_endpoint_key("http://a:8000/v1", "sk-a")
        setup_mod.move_endpoint_key("http://a:8000/v1", "http://a:8000/v1/")
        assert setup_mod.get_endpoint_key("http://a:8000/v1") == "sk-a"

    def test_a_host_with_no_key_moves_nothing(self):
        setup_mod.move_endpoint_key("http://old:8000/v1", "http://new:8000/v1")
        assert setup_mod.get_endpoint_key("http://new:8000/v1") is None


class TestLegacyKeyFallback:
    """The provider-named secrets still authenticate an endpoint that has no
    key of its own, so an install predating per-endpoint keys keeps working."""

    @pytest.fixture(autouse=True)
    def _no_keychain(self, monkeypatch):
        self.store = _fake_keystore(monkeypatch)
        for var in (
            "OPENROUTER_API_KEY",
            "OPENAI_API_KEY",
            "OLLAMA_API_KEY",
            "VLLM_API_KEY",
            "HF_TOKEN",
        ):
            monkeypatch.delenv(var, raising=False)

    @pytest.mark.parametrize(
        "host,expected",
        [
            ("https://openrouter.ai/api/v1", "host_key"),
            ("https://api.openai.com/v1", "openai_api_key"),
            ("https://ollama.com", "ollama_api_key"),
            ("https://ollama.ai", "ollama_api_key"),
            ("https://router.huggingface.co/v1", "huggingface_token"),
            ("https://huggingface.co/api/v1", "huggingface_token"),
            ("http://localhost:8000/v1", "vllm_api_key"),
            ("http://localhost:11434/v1", "vllm_api_key"),
        ],
    )
    def test_url_selects_the_legacy_secret(self, host, expected):
        assert setup_mod.legacy_key_for(host)[0] == expected

    @pytest.mark.parametrize(
        "host,required",
        [
            ("https://openrouter.ai/api/v1", True),
            ("https://api.openai.com/v1", True),
            ("https://ollama.com", True),
            ("https://router.huggingface.co/v1", True),
            ("http://localhost:8000/v1", False),
        ],
    )
    def test_only_some_providers_cannot_answer_without_a_key(self, host, required):
        assert setup_mod.legacy_key_for(host)[3] is required

    def test_an_endpoints_own_key_wins_over_the_fallback(self):
        self.store["vllm_api_key"] = "sk-old"
        setup_mod.store_endpoint_key("http://a:8000/v1", "sk-new")
        assert setup_mod.endpoint_key_source("http://a:8000/v1") == "endpoint"

    def test_the_fallback_is_named_when_it_is_what_applies(self):
        self.store["vllm_api_key"] = "sk-old"
        assert setup_mod.endpoint_key_source("http://a:8000/v1") == "vllm_api_key"

    def test_nothing_anywhere_is_reported_as_nothing(self):
        assert setup_mod.endpoint_key_source("http://a:8000/v1") is None

    def test_a_positional_key_counts_when_named(self):
        """An extra key name is checked even when no URL selects it."""
        self.store["vllm_api_key"] = "sk-2"
        assert (
            setup_mod.endpoint_key_source("https://openrouter.ai/api/v1", ("vllm_api_key",))
            == "vllm_api_key"
        )


class TestEndpointEditor:
    @pytest.fixture(autouse=True)
    def _no_keychain(self, monkeypatch):
        """The editor stores endpoint keys for real — keep them off the
        developer's login keychain."""
        self.store = _fake_keystore(monkeypatch)

    def test_adds_an_endpoint_with_priority(self, capsys):
        cfg = {"serving": {"host": "http://a:8000/v1"}}
        _drive_editor(cfg, ["a", "https://ollama.com", "glm-5.1:cloud", "ollama", "2", ""])
        assert cfg["serving"]["endpoints"] == [
            {"host": "http://a:8000/v1", "priority": 0},
            {
                "name": "ollama",
                "host": "https://ollama.com",
                "model": "glm-5.1:cloud",
                "priority": 2,
            },
        ]
        # Promoting to a list must retire the settings it supersedes.
        assert "host" not in cfg["serving"]

    def test_reads_the_plain_host_setting(self, capsys):
        cfg = {"serving": {"host": "http://a:8000/v1", "model": "qwen3"}}
        _drive_editor(cfg, [""])
        out = capsys.readouterr().out
        assert "http://a:8000/v1" in out and "qwen3" in out

    def test_untouched_plain_config_keeps_its_shape(self):
        cfg = {"serving": {"host": "http://a:8000/v1"}}
        _drive_editor(cfg, [""])
        assert cfg["serving"]["host"] == "http://a:8000/v1"
        assert "endpoints" not in cfg["serving"]

    def test_priority_promotes_to_the_list_shape(self):
        cfg = {"serving": {"host": "http://a:8000/v1"}}
        _drive_editor(cfg, ["a", "http://b:8000/v1", "", "", "1", "", ""])
        assert cfg["serving"]["endpoints"] == [
            {"host": "http://a:8000/v1", "priority": 0},
            {"host": "http://b:8000/v1", "priority": 1},
        ]
        assert "host" not in cfg["serving"]

    def test_last_endpoint_can_be_deleted(self, capsys):
        cfg = {"serving": {"host": "http://a:8000/v1", "model": "m", "load_balancer": "sticky"}}
        _drive_editor(cfg, ["d 1", ""])
        assert "No endpoints configured" in capsys.readouterr().out
        # The delete is saved, not silently undone by keeping the old host.
        assert cfg["serving"] == {"load_balancer": "sticky"}

    def test_last_list_endpoint_can_be_deleted(self):
        cfg = {"serving": {"endpoints": [{"host": "http://a:8000/v1", "priority": 1}]}}
        _drive_editor(cfg, ["d 1", ""])
        assert "endpoints" not in cfg["serving"] and "host" not in cfg["serving"]

    def test_adding_a_model_on_the_same_host_keeps_the_first(self):
        cfg = {
            "serving": {"endpoints": [{"host": "https://ollama.com", "model": "a", "priority": 1}]}
        }
        _drive_editor(cfg, ["a", "https://ollama.com", "b", "", "", ""])
        assert [e["model"] for e in cfg["serving"]["endpoints"]] == ["a", "b"]

    def test_edit_changes_the_addressed_row(self):
        cfg = {
            "serving": {
                "endpoints": [
                    {"host": "http://a:8000/v1", "priority": 1},
                    {"host": "http://b:8000/v1", "priority": 2},
                ]
            }
        }
        _drive_editor(cfg, ["e 2", "http://c:8000/v1", "", "", "", ""])
        assert [e["host"] for e in cfg["serving"]["endpoints"]] == [
            "http://a:8000/v1",
            "http://c:8000/v1",
        ]

    def test_row_numbers_are_stable_across_reordering(self, capsys):
        """Row N addresses the same endpoint before and after a re-rank."""
        cfg = {
            "serving": {
                "endpoints": [
                    {"host": "http://a:8000/v1", "priority": 0},
                    {"host": "http://b:8000/v1", "priority": 0},
                ]
            }
        }
        # Rank row 1 behind row 2, then edit row 1 — it must still be host a.
        _drive_editor(cfg, ["p 1", "5", "e 1", "http://a2:8000/v1", "", "", "", ""])
        by_host = {e["host"]: e for e in cfg["serving"]["endpoints"]}
        assert by_host["http://a2:8000/v1"]["priority"] == 5

    def test_duplicate_host_rejected(self, capsys):
        """Same URL *and* same model is the same endpoint twice."""
        cfg = {"serving": {"host": "http://a:8000/v1"}}
        _drive_editor(cfg, ["a", "http://a:8000/v1", "", "", "", ""])
        assert "already configured" in capsys.readouterr().out
        assert "endpoints" not in cfg["serving"]

    def test_a_second_model_on_one_ollama_host_is_accepted(self, capsys):
        """Ollama cloud is one host serving many models. Adding a second
        model on the same URL used to be refused as a duplicate and silently
        dropped, so only the first model was ever saved."""
        cfg = {"serving": {"endpoints": [{"host": "https://ollama.com", "model": "glm-5.3:cloud"}]}}
        _drive_editor(cfg, ["a", "https://ollama.com", "qwen3:cloud", "cloud2", "", ""])
        assert "already configured" not in capsys.readouterr().out
        assert cfg["serving"]["endpoints"] == [
            {"host": "https://ollama.com", "model": "glm-5.3:cloud", "priority": 0},
            {"name": "cloud2", "host": "https://ollama.com", "model": "qwen3:cloud", "priority": 0},
        ]

    def test_the_same_model_twice_is_still_refused(self, capsys):
        cfg = {"serving": {"endpoints": [{"host": "https://ollama.com", "model": "glm-5.3:cloud"}]}}
        _drive_editor(cfg, ["a", "https://ollama.com", "glm-5.3:cloud", "", "", ""])
        assert "already configured" in capsys.readouterr().out
        # Still one endpoint, written back in the short single-host shape.
        assert cfg["serving"]["host"] == "https://ollama.com"
        assert cfg["serving"]["model"] == "glm-5.3:cloud"
        assert "endpoints" not in cfg["serving"]

    def test_the_fallback_note_names_the_ollama_rule(self, capsys):
        """The table says requests are spread across all endpoints, which is
        not true of the Ollama rows while the implicit rule is on."""
        cfg = {
            "serving": {
                "endpoints": [
                    {"host": "http://a:8000/v1"},
                    {"host": "https://ollama.com", "model": "glm-5.3:cloud"},
                ]
            }
        }
        _drive_editor(cfg, [""])
        out = capsys.readouterr().out
        assert "fallback-only" in out
        assert "ollama_fallback_only" in out

    def test_add_with_no_url_is_cancelled(self, capsys):
        cfg = {"serving": {"host": "http://a:8000/v1"}}
        _drive_editor(cfg, ["a", "", "", "", "", ""])
        assert "nothing added" in capsys.readouterr().out
        assert cfg["serving"]["host"] == "http://a:8000/v1"

    def test_first_endpoint_offered_on_empty_config(self):
        cfg = {}
        _drive_editor(cfg, ["", "", "", "", ""])
        assert cfg["serving"]["host"] == setup_mod.DEFAULT_HOST

    def test_an_added_endpoints_key_goes_to_the_keychain(self):
        cfg = {"serving": {"host": "http://a:8000/v1"}}
        _drive_editor(cfg, ["a", "http://b:8000/v1", "", "", "0", ""], keys=["sk-b"])
        assert setup_mod.get_endpoint_key("http://b:8000/v1") == "sk-b"

    def test_a_key_never_reaches_the_config_file(self):
        """config.yaml gets copied around and pasted into issues; the
        keychain does not."""
        cfg = {"serving": {"host": "http://a:8000/v1"}}
        _drive_editor(cfg, ["a", "http://b:8000/v1", "", "", "0", ""], keys=["sk-b"])
        import yaml

        assert "sk-b" not in yaml.safe_dump(cfg)

    def test_blank_keeps_the_stored_key(self):
        setup_mod.store_endpoint_key("http://a:8000/v1", "sk-a")
        cfg = {"serving": {"host": "http://a:8000/v1"}}
        _drive_editor(cfg, ["e 1", "", "", "", "", ""], keys=[""])
        assert setup_mod.get_endpoint_key("http://a:8000/v1") == "sk-a"

    def test_a_dash_clears_the_stored_key(self):
        setup_mod.store_endpoint_key("http://a:8000/v1", "sk-a")
        cfg = {"serving": {"host": "http://a:8000/v1"}}
        _drive_editor(cfg, ["e 1", "", "", "", "", ""], keys=["-"])
        assert setup_mod.get_endpoint_key("http://a:8000/v1") is None

    def test_editing_the_url_carries_the_key_across(self):
        setup_mod.store_endpoint_key("http://a:8000/v1", "sk-a")
        cfg = {"serving": {"host": "http://a:8000/v1"}}
        _drive_editor(cfg, ["e 1", "http://c:8000/v1", "", "", "", ""], keys=[""])
        assert setup_mod.get_endpoint_key("http://c:8000/v1") == "sk-a"
        assert setup_mod.get_endpoint_key("http://a:8000/v1") is None

    def test_the_table_says_where_each_key_comes_from(self, capsys):
        setup_mod.store_endpoint_key("http://a:8000/v1", "sk-a")
        cfg = {"serving": {"host": "http://a:8000/v1"}}
        _drive_editor(cfg, [""])
        out = capsys.readouterr().out
        assert "KEY" in out
        rows = {
            ln.split()[2]: ln
            for ln in out.splitlines()
            if "http://" in ln and ln.strip()[0].isdigit()
        }
        assert "set" in rows["http://a:8000/v1"]

    def test_bad_row_number_is_reported_not_raised(self, capsys):
        cfg = {"serving": {"host": "http://a:8000/v1"}}
        _drive_editor(cfg, ["p 9", "e abc", ""])
        out = capsys.readouterr().out
        assert "No row 9" in out
        assert "not a row number" in out

    def test_unknown_command_is_reported(self, capsys):
        cfg = {"serving": {"host": "http://a:8000/v1"}}
        _drive_editor(cfg, ["frobnicate", ""])
        assert "Unknown command" in capsys.readouterr().out

    def test_non_numeric_priority_keeps_current(self, capsys):
        cfg = {"serving": {"endpoints": [{"host": "http://a:8000/v1", "priority": 3}]}}
        _drive_editor(cfg, ["p 1", "high", ""])
        assert cfg["serving"]["endpoints"][0]["priority"] == 3


# ── Presets and known endpoints ────────────────────────────────────────────────


class TestEndpointPresets:
    def test_the_eight_providers_are_preset(self):
        names = [name for name, _ in setup_mod.ENDPOINT_PRESETS]
        for expected in (
            "ollama",
            "vllm",
            "sglang",
            "openrouter",
            "vercel",
            "openai",
            "claude",
            "ollama-cloud",
        ):
            assert expected in names

    def test_preset_urls_are_canonical(self):
        urls = dict(setup_mod.ENDPOINT_PRESETS)
        assert urls["openrouter"] == "https://openrouter.ai/api/v1"
        assert urls["openai"] == "https://api.openai.com/v1"
        assert urls["vercel"] == "https://ai-gateway.vercel.sh/v1"
        assert urls["claude"] == "https://api.anthropic.com/v1"
        assert urls["ollama"] == "http://localhost:11434/v1"
        assert urls["vllm"] == "http://localhost:8000/v1"
        assert urls["sglang"] == "http://localhost:30000/v1"
        assert urls["ollama-cloud"] == "https://ollama.com"

    def test_a_number_resolves_to_its_preset(self):
        assert setup_mod._resolve_host_input("1", "") == "http://localhost:11434/v1"
        assert setup_mod._resolve_host_input("4", "") == "https://openrouter.ai/api/v1"

    def test_the_ollama_cloud_preset_is_the_documented_spelling(self):
        """api.ollama.com is an undocumented alias that 301s everything
        outside /api; the preset must name the host Ollama documents."""
        assert setup_mod._resolve_host_input("8", "") == "https://ollama.com"

    def test_every_preset_number_resolves_to_its_own_url(self):
        """A preset number must return the preset it names, not a fixed one."""
        for i, (name, url) in enumerate(setup_mod.ENDPOINT_PRESETS, 1):
            assert setup_mod._resolve_host_input(str(i), "") == url, name

    def test_a_number_out_of_range_is_rejected(self, capsys):
        assert setup_mod._resolve_host_input("99", "") is None
        assert "names none of them" in capsys.readouterr().out

    def test_a_url_is_taken_as_written(self):
        assert setup_mod._resolve_host_input("http://gpu:8000/v1", "") == "http://gpu:8000/v1"

    def test_blank_keeps_the_default(self):
        assert setup_mod._resolve_host_input("", "http://d:1") == "http://d:1"

    def test_adding_by_number_writes_the_preset_url(self):
        cfg = {}
        # first add: host "4" (openrouter), key blank, model blank, name
        # blank, priority 0 — then done
        _drive_editor(cfg, ["4", "", "", "", "0", ""])
        assert cfg["serving"]["host"] == "https://openrouter.ai/api/v1"


class TestKnownEndpoints:
    def test_configured_rows_come_first_and_are_marked(self):
        cfg = {
            "serving": {
                "endpoints": [
                    {"host": "http://a:8000/v1", "priority": 2},
                    {"host": "http://b:8000/v1", "priority": 1},
                ]
            }
        }
        eps = setup_mod.known_endpoints(cfg)
        assert eps[0]["host"] == "http://a:8000/v1"
        assert eps[0]["configured"] and eps[1]["configured"]
        assert not any(e["configured"] for e in eps[2:])

    def test_presets_appear_even_when_unconfigured(self):
        eps = setup_mod.known_endpoints({"serving": {"host": "http://a:8000/v1"}})
        hosts = {e["host"]: e for e in eps}
        assert hosts["https://openrouter.ai/api/v1"]["preset"] == "openrouter"
        assert not hosts["https://openrouter.ai/api/v1"]["configured"]

    def test_a_stored_key_makes_its_host_known(self, monkeypatch, tmp_path):
        monkeypatch.setattr(setup_mod, "_SECRETS_PATH", str(tmp_path / "secrets.yaml"))
        monkeypatch.setenv("ONIT_ALLOW_FILE_SECRETS", "1")
        setup_mod._file_store_secret("endpoint_key:http://stored:9999/v1", "sk-test")
        eps = setup_mod.known_endpoints({"serving": {"host": "http://a:8000/v1"}})
        stored = [e for e in eps if e["host"] == "http://stored:9999/v1"]
        assert len(stored) == 1
        assert stored[0]["key"] == "endpoint"
        assert not stored[0]["configured"]

    def test_a_host_is_listed_once(self):
        cfg = {"serving": {"host": "http://localhost:8000/v1"}}
        eps = setup_mod.known_endpoints(cfg)
        hosts = [e["host"] for e in eps]
        assert hosts.count("http://localhost:8000/v1") == 1
        # The vllm preset and the configured host are the same endpoint.
        assert eps[hosts.index("http://localhost:8000/v1")]["configured"]

    def test_the_key_is_where_it_comes_from(self, monkeypatch):
        monkeypatch.setattr(
            setup_mod,
            "get_endpoint_key",
            lambda host, name=None: "sk-x" if host == "https://api.openai.com/v1" else None,
        )
        monkeypatch.setattr(setup_mod, "get_secret", lambda key: None)
        monkeypatch.setattr("os.environ.get", lambda k, d=None: None)
        eps = {e["host"]: e for e in setup_mod.known_endpoints({})}
        assert eps["https://api.openai.com/v1"]["key"] == "endpoint"
        assert eps["https://openrouter.ai/api/v1"]["key"] is None

    def test_the_known_section_prints_only_the_unconfigured(self, capsys):
        cfg = {"serving": {"host": "http://localhost:8000/v1"}}
        setup_mod._print_known_endpoints(cfg)
        out = capsys.readouterr().out
        assert "openrouter" in out
        assert "http://localhost:8000/v1" not in out

    def test_nothing_prints_when_everything_is_configured(self, capsys, monkeypatch):
        monkeypatch.setattr(
            setup_mod,
            "known_endpoints",
            lambda cfg: [
                {
                    "host": "http://a:8000/v1",
                    "model": "",
                    "key": "endpoint",
                    "configured": True,
                    "preset": None,
                }
            ],
        )
        setup_mod._print_known_endpoints({})
        assert capsys.readouterr().out == ""


# ── Ollama cloud keys: per endpoint, shared key as fallback ─────────────────


class TestOllamaSharedKey:
    """An Ollama cloud endpoint's key is per endpoint, like every other
    provider's — two cloud endpoints are often two accounts, and routing
    both to the one shared secret is what made adding a second endpoint
    overwrite the first account's key. An endpoint without its own key
    falls back to the shared ``ollama_api_key`` (web search reads it too),
    so a single-account install still enters the key once."""

    @pytest.fixture(autouse=True)
    def _no_keychain(self, monkeypatch):
        self.store = _fake_keystore(monkeypatch)
        monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
        monkeypatch.delenv("ONIT_ENDPOINT_KEY_HTTPS_API_OLLAMA_COM", raising=False)
        monkeypatch.delenv("ONIT_ENDPOINT_KEY_HTTPS_OLLAMA_COM", raising=False)

    def _answer(self, monkeypatch, answer):
        monkeypatch.setattr(setup_mod.getpass, "getpass", lambda prompt="": answer)

    def test_the_key_is_stored_per_endpoint(self, monkeypatch):
        self._answer(monkeypatch, "sk-ollama")
        setup_mod._prompt_endpoint_key("https://api.ollama.com", None)
        assert setup_mod.get_endpoint_key("https://api.ollama.com") == "sk-ollama"

    def test_two_cloud_endpoints_keep_their_own_keys(self, monkeypatch):
        """The regression this fixes: the second endpoint's key must not
        overwrite the first's."""
        self._answer(monkeypatch, "sk-acct-a")
        setup_mod._prompt_endpoint_key("https://ollama.com", None)
        self._answer(monkeypatch, "sk-acct-b")
        setup_mod._prompt_endpoint_key("https://api.ollama.com", None)
        assert setup_mod.get_endpoint_key("https://ollama.com") == "sk-acct-a"
        assert setup_mod.get_endpoint_key("https://api.ollama.com") == "sk-acct-b"

    def test_blank_keeps_the_stored_endpoint_key(self, monkeypatch):
        setup_mod.store_endpoint_key("https://ollama.com", "sk-a")
        self._answer(monkeypatch, "")
        setup_mod._prompt_endpoint_key("https://ollama.com", None)
        assert setup_mod.get_endpoint_key("https://ollama.com") == "sk-a"

    def test_a_dash_clears_the_endpoint_key(self, monkeypatch):
        setup_mod.store_endpoint_key("https://ollama.com", "sk-a")
        self._answer(monkeypatch, "-")
        setup_mod._prompt_endpoint_key("https://ollama.com", None)
        assert setup_mod.get_endpoint_key("https://ollama.com") is None

    def test_the_fallback_names_the_shared_key(self, monkeypatch):
        """No endpoint key stored: the fallback is the shared secret web
        search also reads, so a single-account install enters the key once."""
        setup_mod.store_secret("ollama_api_key", "sk-ollama")
        assert setup_mod.endpoint_key_source("https://api.ollama.com") == "ollama_api_key"
        assert setup_mod.endpoint_key_label("https://api.ollama.com") == "ollama_api_key"

    def test_an_older_endpoint_stored_key_is_promoted(self):
        setup_mod.store_endpoint_key("https://ollama.com", "sk-old")
        setup_mod.migrate_ollama_key()
        assert setup_mod.get_secret("ollama_api_key") == "sk-old"
        assert setup_mod.get_endpoint_key("https://ollama.com") is None

    def test_two_accounts_on_one_model_keep_their_own_keys(self, monkeypatch):
        """The regression this fixes: the second account — same URL, same
        model, distinct label — gets its own key slot, and the first
        account's key survives."""
        setup_mod.store_endpoint_key("https://ollama.com", "sk-acct-a")
        self._answer(monkeypatch, "sk-acct-b")
        setup_mod._prompt_endpoint_key("https://ollama.com", None, "work")
        assert setup_mod.get_endpoint_key("https://ollama.com") == "sk-acct-a"
        assert setup_mod.get_endpoint_key("https://ollama.com", "work") == "sk-acct-b"
        # An unlabeled lookup does not read the labeled slot.
        assert setup_mod.get_endpoint_key("https://ollama.com") != "sk-acct-b"

    def test_a_labeled_slot_falls_back_to_the_url_slot(self):
        """A key stored before the entry was named keeps working when the
        entry later carries a label and no key of its own."""
        setup_mod.store_endpoint_key("https://ollama.com", "sk-plain")
        assert setup_mod.get_endpoint_key("https://ollama.com", "work") == "sk-plain"

    def test_editing_a_label_follows_the_key(self):
        """Renaming an account must not strand its key under the old label."""
        setup_mod.store_endpoint_key("https://ollama.com", "sk-a", "work")
        setup_mod.rename_endpoint_account("https://ollama.com", "work", "home")
        assert setup_mod.get_endpoint_key("https://ollama.com", "home") == "sk-a"
        assert setup_mod.get_endpoint_key("https://ollama.com", "work") is None

    def test_a_rename_does_not_overwrite_another_account(self):
        """Renaming onto a label that already holds a key leaves that key
        where it is — the entry's old key is dropped, not the other's."""
        setup_mod.store_endpoint_key("https://ollama.com", "sk-a", "work")
        setup_mod.store_endpoint_key("https://ollama.com", "sk-b", "home")
        setup_mod.rename_endpoint_account("https://ollama.com", "work", "home")
        assert setup_mod.get_endpoint_key("https://ollama.com", "home") == "sk-b"
        assert setup_mod.get_endpoint_key("https://ollama.com", "work") is None

    def test_move_endpoint_key_moves_labeled_slots_too(self):
        setup_mod.store_endpoint_key("https://old:8000/v1", "sk-a", "work")
        setup_mod.store_endpoint_key("https://old:8000/v1", "sk-b")
        setup_mod.move_endpoint_key("https://old:8000/v1", "https://new:8000/v1", names=("work",))
        assert setup_mod.get_endpoint_key("https://new:8000/v1", "work") == "sk-a"
        assert setup_mod.get_endpoint_key("https://new:8000/v1") == "sk-b"
        assert setup_mod.get_endpoint_key("https://old:8000/v1", "work") is None

    def test_duplicate_add_offers_a_label_and_then_succeeds(self, monkeypatch):
        """The wizard's duplicate refusal turns into a label prompt; the
        labeled entry is then added as a second account."""
        entries = [{"host": "https://ollama.com", "model": "glm-5.3-flash", "priority": 0}]
        self._answer(monkeypatch, "sk-b")
        answers = iter(["https://ollama.com", "glm-5.3-flash", ""])

        def fake_input(prompt=""):
            return next(answers)

        # Simulate the add loop's duplicate branch by hand: identity match
        # with no label must not be silently dropped, and a labeled entry
        # must be accepted by identity comparison.
        new = {
            "host": "https://ollama.com",
            "model": "glm-5.3-flash",
            "name": "second",
            "priority": 0,
        }
        assert setup_mod.entry_identity(entries[0]) != setup_mod.entry_identity(new)
        setup_mod._prompt_endpoint_key(new["host"], None, new["name"])
        assert setup_mod.get_endpoint_key("https://ollama.com", "second") == "sk-b"
        assert setup_mod.get_endpoint_key("https://ollama.com") is None

    def test_wizard_duplicate_add_offers_a_label_when_first_is_unlabeled(self, monkeypatch, capsys):
        """The regression this fixes: the label offer was guarded by 'no
        existing entry on the host is unlabeled' -- but the first account is
        itself unlabeled, so the offer never fired and the second add was
        refused outright. Driving the real editor: unlabeled first account,
        duplicate add, label accepted, second key stored under the label."""
        setup_mod.store_endpoint_key("https://ollama.com", "sk-a")
        cfg = {
            "serving": {
                "endpoints": [
                    {"host": "https://ollama.com", "model": "glm-5.3-flash", "priority": 0}
                ]
            }
        }
        _drive_editor(
            cfg,
            # a, host, model, label(blank), priority, then the duplicate
            # branch's label prompt. Keys: the first getpass keeps sk-a,
            # the labeled account's getpass is sk-b.
            ["a", "https://ollama.com", "glm-5.3-flash", "", "0", "acct2"],
            keys=["", "sk-b"],
        )
        out = capsys.readouterr().out
        assert "is already configured" in out
        assert cfg["serving"]["endpoints"] == [
            {"host": "https://ollama.com", "model": "glm-5.3-flash", "priority": 0},
            {
                "name": "acct2",
                "host": "https://ollama.com",
                "model": "glm-5.3-flash",
                "priority": 0,
            },
        ]
        assert setup_mod.get_endpoint_key("https://ollama.com") == "sk-a"
        assert setup_mod.get_endpoint_key("https://ollama.com", "acct2") == "sk-b"

    def test_wizard_duplicate_add_blank_label_still_refuses(self, capsys):
        cfg = {
            "serving": {
                "endpoints": [
                    {"host": "https://ollama.com", "model": "glm-5.3-flash", "priority": 0}
                ]
            }
        }
        _drive_editor(cfg, ["a", "https://ollama.com", "glm-5.3-flash", "", "0", ""])
        assert "is already configured" in capsys.readouterr().out
        # Written back in the short single-host shape: still one entry.
        assert cfg["serving"]["host"] == "https://ollama.com"
        assert cfg["serving"]["model"] == "glm-5.3-flash"

    def test_migration_stops_when_the_shared_key_is_set(self):
        setup_mod.store_secret("ollama_api_key", "sk-new")
        setup_mod.store_endpoint_key("https://ollama.com", "sk-old")
        setup_mod.migrate_ollama_key()
        assert setup_mod.get_secret("ollama_api_key") == "sk-new"
        assert setup_mod.get_endpoint_key("https://ollama.com") == "sk-old"

    def test_a_local_ollama_endpoint_keeps_its_own_prompt(self, monkeypatch):
        self._answer(monkeypatch, "sk-x")
        setup_mod._prompt_endpoint_key("http://localhost:11434", None)
        assert setup_mod.get_endpoint_key("http://localhost:11434") == "sk-x"
        assert setup_mod.get_secret("ollama_api_key") is None

    def test_local_ollama_hint_does_not_name_the_vllm_fallback(self, monkeypatch):
        """A keyless local endpoint must not read like a key is required:
        the legacy catch-all would name vllm_api_key, which is misleading."""
        monkeypatch.delenv("VLLM_API_KEY", raising=False)
        prompts: list[str] = []
        monkeypatch.setattr(
            setup_mod.getpass, "getpass", lambda prompt="": prompts.append(prompt) or ""
        )
        setup_mod._prompt_endpoint_key("http://localhost:11434", None)
        assert "not needed for local Ollama" in prompts[0]
        assert "vllm_api_key" not in prompts[0]

    def test_the_model_reader_finds_the_shared_key(self):
        """chat.py resolves an Ollama endpoint's key through the legacy map;
        the shared name is what that map selects."""
        setup_mod.store_secret("ollama_api_key", "sk-ollama")
        assert setup_mod.endpoint_key_source("https://api.ollama.com") == "ollama_api_key"


class TestIntegrationsSkip:
    """The Integrations section shows, not asks, only what the endpoint
    editor stored *in this run*.

    A key that was already there is the one a rerun exists to change, so it
    is always asked for.
    """

    @pytest.fixture(autouse=True)
    def _no_keychain(self, monkeypatch):
        self.store = _fake_keystore(monkeypatch)
        monkeypatch.setattr(setup_mod, "_OLLAMA_KEY_ENTERED_THIS_RUN", False)

    def test_the_ollama_key_is_skipped_when_entered_this_run(self, monkeypatch):
        cfg = {
            "serving": {"endpoints": [{"host": "https://api.ollama.com", "model": "glm-5.3:cloud"}]}
        }
        setup_mod.store_secret("ollama_api_key", "sk-ollama")
        monkeypatch.setattr(setup_mod, "_OLLAMA_KEY_ENTERED_THIS_RUN", True)
        assert setup_mod._ollama_skip_set(cfg) == {"ollama_api_key"}

    def test_a_key_from_an_earlier_run_is_still_asked_for(self):
        """The reported bug: a stored key hid the prompt, so it could not be
        replaced from the wizard at all."""
        cfg = {"serving": {"endpoints": [{"host": "https://api.ollama.com"}]}}
        setup_mod.store_secret("ollama_api_key", "sk-ollama")
        assert setup_mod._ollama_skip_set(cfg) == set()

    def test_an_unset_key_is_left_to_integrations(self, monkeypatch):
        cfg = {"serving": {"endpoints": [{"host": "https://api.ollama.com"}]}}
        monkeypatch.setattr(setup_mod, "_OLLAMA_KEY_ENTERED_THIS_RUN", True)
        assert setup_mod._ollama_skip_set(cfg) == set()

    def test_no_ollama_endpoint_no_skip(self, monkeypatch):
        cfg = {"serving": {"endpoints": [{"host": "http://localhost:8000/v1"}]}}
        setup_mod.store_secret("ollama_api_key", "sk-ollama")
        monkeypatch.setattr(setup_mod, "_OLLAMA_KEY_ENTERED_THIS_RUN", True)
        assert setup_mod._ollama_skip_set(cfg) == set()

    def test_a_stored_key_can_be_replaced_from_integrations(self, monkeypatch):
        """Entering a new key at the Integrations prompt overwrites the old."""
        setup_mod.store_secret("ollama_api_key", "sk-old")
        cfg = {"serving": {"endpoints": [{"host": "https://api.ollama.com"}]}}
        monkeypatch.setattr(setup_mod.getpass, "getpass", lambda prompt="": "sk-new")
        secrets = [s for s in setup_mod.INTEGRATION_SECRETS if s[0] == "ollama_api_key"]
        setup_mod._prompt_secrets(secrets, skip=setup_mod._ollama_skip_set(cfg))
        assert setup_mod.get_secret("ollama_api_key") == "sk-new"

    def test_a_stored_key_can_be_cleared_from_integrations(self, monkeypatch):
        setup_mod.store_secret("ollama_api_key", "sk-old")
        cfg = {"serving": {"endpoints": [{"host": "https://api.ollama.com"}]}}
        monkeypatch.setattr(setup_mod.getpass, "getpass", lambda prompt="": "-")
        secrets = [s for s in setup_mod.INTEGRATION_SECRETS if s[0] == "ollama_api_key"]
        setup_mod._prompt_secrets(secrets, skip=setup_mod._ollama_skip_set(cfg))
        assert setup_mod.get_secret("ollama_api_key") is None

    def test_entering_a_key_at_the_endpoint_prompt_marks_the_run(self, monkeypatch):
        """The one case that still skips: the user typed it a moment ago."""
        monkeypatch.setattr(setup_mod.getpass, "getpass", lambda prompt="": "sk-typed")
        setup_mod._prompt_endpoint_key("https://api.ollama.com", None)
        assert setup_mod._OLLAMA_KEY_ENTERED_THIS_RUN is True

    def test_a_local_ollama_key_does_not_mark_the_run(self, monkeypatch):
        """Local Ollama takes no key; a value typed there is not the shared
        one web search reads, so Integrations must still ask."""
        monkeypatch.setattr(setup_mod.getpass, "getpass", lambda prompt="": "sk-typed")
        setup_mod._prompt_endpoint_key("http://localhost:11434/v1", None)
        assert setup_mod._OLLAMA_KEY_ENTERED_THIS_RUN is False

    def test_skipped_secrets_are_shown_not_prompted(self, monkeypatch, capsys):
        setup_mod.store_secret("ollama_api_key", "sk-ollama")
        monkeypatch.setattr(setup_mod, "_OLLAMA_KEY_ENTERED_THIS_RUN", True)
        cfg = {"serving": {"endpoints": [{"host": "https://api.ollama.com"}]}}
        prompts = []

        def _record(prompt=""):
            prompts.append(prompt)
            return ""

        monkeypatch.setattr(setup_mod.getpass, "getpass", _record)
        secrets = [s for s in setup_mod.INTEGRATION_SECRETS if s[0] == "ollama_api_key"]
        setup_mod._prompt_secrets(secrets, skip=setup_mod._ollama_skip_set(cfg))
        assert prompts == []
        out = capsys.readouterr().out
        assert "shared with model access" in out

    def test_unskipped_secrets_still_prompt(self, monkeypatch):
        cfg = {"serving": {"endpoints": [{"host": "http://localhost:8000/v1"}]}}
        monkeypatch.setattr(setup_mod.getpass, "getpass", lambda prompt="": "tvly-new")
        secrets = [s for s in setup_mod.INTEGRATION_SECRETS if s[0] == "tavily_api_key"]
        setup_mod._prompt_secrets(secrets, skip=setup_mod._ollama_skip_set(cfg))
        assert setup_mod.get_secret("tavily_api_key") == "tvly-new"


class TestDeleteNamedSecret:
    """``onit setup --delete`` removes a stored secret by alias, keyring
    key, or endpoint URL — the mechanism the prompts alone did not expose."""

    @pytest.fixture(autouse=True)
    def _no_keychain(self, monkeypatch):
        self.store = _fake_keystore(monkeypatch)

    def test_an_alias_deletes_its_key(self):
        setup_mod.store_secret("tavily_api_key", "tvly-1")
        ok, message = setup_mod.delete_named_secret("tavily")
        assert ok and "deleted tavily_api_key" in message
        assert setup_mod.get_secret("tavily_api_key") is None

    def test_the_full_keyring_key_is_accepted(self):
        setup_mod.store_secret("github_token", "ghp-1")
        ok, message = setup_mod.delete_named_secret("github_token")
        assert ok and "deleted github_token" in message

    def test_google_deletes_both_halves(self):
        setup_mod.store_secret("web_google_client_id", "id-1")
        setup_mod.store_secret("web_google_client_secret", "sec-1")
        ok, message = setup_mod.delete_named_secret("google")
        assert ok
        assert setup_mod.get_secret("web_google_client_id") is None
        assert setup_mod.get_secret("web_google_client_secret") is None

    def test_an_unset_key_is_reported_not_forgotten(self):
        ok, message = setup_mod.delete_named_secret("tavily")
        assert ok and "was not set" in message

    def test_an_unknown_name_is_refused(self):
        ok, message = setup_mod.delete_named_secret("frobnicate")
        assert not ok and "unknown secret" in message
        assert "tavily" in message  # the known names are listed

    def test_an_endpoint_url_deletes_its_key(self):
        setup_mod.store_endpoint_key("http://a:8000/v1", "sk-a")
        ok, message = setup_mod.delete_named_secret("http://a:8000/v1/")
        assert ok and "http://a:8000/v1" in message
        assert setup_mod.get_endpoint_key("http://a:8000/v1") is None


class TestEffectiveDataPath:
    """``--show`` names the data path the runtime will actually use."""

    def test_unset_falls_back_to_sandbox_default(self):
        assert setup_mod._effective_data_path({}).endswith("/sandbox")

    def test_configured_value_is_expanded(self):
        path = setup_mod._effective_data_path({"data_path": "~/work"})
        assert "~" not in path and path.endswith("/work")

    def test_show_prints_the_effective_default_when_unset(self, monkeypatch, capsys):
        _patch_secrets(monkeypatch, set())
        monkeypatch.setattr(setup_mod, "_load_config", lambda: {})
        setup_mod.show_config()
        out = capsys.readouterr().out
        assert "Data path (default in effect)" in out
        assert "/sandbox" in out

    def test_show_does_not_print_a_second_line_when_set(self, monkeypatch, capsys):
        _patch_secrets(monkeypatch, set())
        monkeypatch.setattr(setup_mod, "_load_config", lambda: {"data_path": "/tmp/work"})
        setup_mod.show_config()
        out = capsys.readouterr().out
        assert "/tmp/work" in out
        assert "default in effect" not in out


class TestMultipleOllamaKeys:
    """Two or more Ollama accounts: numbered slots, dense, primary untouched."""

    def test_numbered_slots_exist(self, monkeypatch):
        _patch_secrets(monkeypatch, {"ollama_api_key", "ollama_api_key_2"})
        assert setup_mod.ollama_secret_keys() == ["ollama_api_key", "ollama_api_key_2"]

    def test_slots_stop_at_first_unset(self, monkeypatch):
        _patch_secrets(monkeypatch, {"ollama_api_key", "ollama_api_key_3"})
        assert setup_mod.ollama_secret_keys() == ["ollama_api_key"]

    def test_empty_when_no_key(self, monkeypatch):
        _patch_secrets(monkeypatch, set())
        assert setup_mod.ollama_keys() == []

    def test_unnumbered_key_is_the_primary(self, monkeypatch):
        _patch_secrets(monkeypatch, {"ollama_api_key_2"})
        # The primary slot is listed first for position stability, but a slot
        # with no value behind it yields no key. A deleted primary with an
        # extra still standing is usable: the extra becomes the only key.
        assert setup_mod.ollama_keys() == ["dummy"]
        assert setup_mod.ollama_secret_keys() == ["ollama_api_key", "ollama_api_key_2"]

    def test_delete_alias_covers_numbered_slots(self, monkeypatch):
        present = {"ollama_api_key", "ollama_api_key_2", "ollama_api_key_3"}
        _patch_secrets(monkeypatch, present)
        ok, message = setup_mod.delete_named_secret("ollama")
        assert ok
        for key in present:
            assert f"deleted {key}" in message

    def test_show_lists_extra_keys(self, monkeypatch, capsys):
        _patch_secrets(monkeypatch, {"ollama_api_key_2"})
        monkeypatch.setattr(setup_mod, "_load_config", lambda: {})
        setup_mod.show_config()
        out = capsys.readouterr().out
        assert "Additional Ollama API key 1" in out

    def test_show_omits_absent_extra_keys(self, monkeypatch, capsys):
        _patch_secrets(monkeypatch, {"ollama_api_key"})
        monkeypatch.setattr(setup_mod, "_load_config", lambda: {})
        setup_mod.show_config()
        assert "Additional Ollama API key" not in capsys.readouterr().out


class TestFileSecretsOptIn:
    """The plaintext secrets.yaml fallback never activates by default.

    Deleting ~/.onit/secrets.yaml must be enough to be rid of it: with a
    working OS keychain, secrets go to the keychain, to env vars, or nowhere
    -- the file is only written when ONIT_ALLOW_FILE_SECRETS is set.

    "No usable keychain" is the exception, and it is deliberate: there the
    file is the only store, so it is read without an opt-in. Refusing would
    lose a key the person already agreed to save, and it is exactly what
    made a key saved on a keyring-less Ubuntu box vanish from the endpoint
    table once the keyring package was installed without a Secret Service.
    """

    def _patch(self, monkeypatch, tmp_path, keychain: bool = True):
        """A box with a working keychain (default) or one with none."""
        monkeypatch.setattr(setup_mod, "KEYRING_AVAILABLE", keychain)
        monkeypatch.setattr(setup_mod, "_keyring_usable", lambda: keychain)
        monkeypatch.setattr(setup_mod, "_SECRETS_PATH", tmp_path / "secrets.yaml")
        monkeypatch.delenv("ONIT_ALLOW_FILE_SECRETS", raising=False)
        # env vars outrank the keychain and the file; clear the mapped one
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)

    def test_store_refuses_without_opt_in(self, monkeypatch, tmp_path):
        self._patch(monkeypatch, tmp_path)
        with pytest.raises(RuntimeError, match="ONIT_ALLOW_FILE_SECRETS"):
            setup_mod.store_secret("github_token", "ghp-x")

    def test_no_file_is_created_without_opt_in(self, monkeypatch, tmp_path):
        self._patch(monkeypatch, tmp_path)
        with pytest.raises(RuntimeError):
            setup_mod.store_secret("github_token", "ghp-x")
        assert not (tmp_path / "secrets.yaml").exists()

    def test_get_reads_nothing_without_opt_in(self, monkeypatch, tmp_path):
        self._patch(monkeypatch, tmp_path)
        (tmp_path / "secrets.yaml").write_text("github_token: ghp-x\n")
        assert setup_mod.get_secret("github_token") is None

    def test_names_hidden_without_opt_in(self, monkeypatch, tmp_path):
        self._patch(monkeypatch, tmp_path)
        (tmp_path / "secrets.yaml").write_text("endpoint_key:http://x:1/v1: k\n")
        assert setup_mod._file_secrets_names() == []

    def test_opt_in_restores_the_fallback(self, monkeypatch, tmp_path):
        self._patch(monkeypatch, tmp_path)
        monkeypatch.setenv("ONIT_ALLOW_FILE_SECRETS", "1")
        setup_mod.store_secret("github_token", "ghp-x")
        assert (tmp_path / "secrets.yaml").is_file()
        assert setup_mod.get_secret("github_token") == "ghp-x"

    def test_opt_in_value_variants(self, monkeypatch, tmp_path):
        self._patch(monkeypatch, tmp_path)
        for v in ("1", "true", "YES", "on", " True "):
            monkeypatch.setenv("ONIT_ALLOW_FILE_SECRETS", v)
            assert setup_mod._file_secrets_allowed() is True
        for v in ("", "0", "false", "no", "off", "2"):
            monkeypatch.setenv("ONIT_ALLOW_FILE_SECRETS", v)
            assert setup_mod._file_secrets_allowed() is False

    def test_no_keychain_does_not_opt_the_file_in_by_itself(self, monkeypatch, tmp_path):
        """A missing keychain is not consent: the file stays off until asked.

        An earlier revision read the file unconditionally whenever no keychain
        was usable, to keep a key saved on a keyring-less box visible. That
        made the plaintext file the default on every headless machine -- the
        opposite of what this class exists to guarantee -- and it hid the
        consent question, because the file already looked opted in. The key
        is not lost: setup asks before the key is typed, and the answer is
        recorded in the file itself.
        """
        self._patch(monkeypatch, tmp_path, keychain=False)
        (tmp_path / "secrets.yaml").write_text("github_token: ghp-x\n")
        assert setup_mod._file_secrets_allowed() is False
        assert setup_mod.get_secret("github_token") is None

    def test_the_consent_marker_in_the_file_is_enough(self, monkeypatch, tmp_path):
        """One yes at the prompt covers every later read, no env var needed."""
        self._patch(monkeypatch, tmp_path, keychain=False)
        (tmp_path / "secrets.yaml").write_text("_allow_file_secrets: true\ngithub_token: ghp-x\n")
        # The marker is read consent: the key is served, no env var exported.
        assert setup_mod._file_secrets_readable() is True
        assert setup_mod.get_secret("github_token") == "ghp-x"
        # ...but it never re-arms writes; only the env var does that.
        assert setup_mod._file_secrets_allowed() is False

    def test_a_keychain_keeps_the_file_off_limits(self, monkeypatch, tmp_path):
        """With a keychain, an un-opted-in file is still invisible."""
        self._patch(monkeypatch, tmp_path, keychain=True)
        (tmp_path / "secrets.yaml").write_text("github_token: ghp-x\n")
        assert setup_mod._file_secrets_allowed() is False
        assert setup_mod.get_secret("github_token") is None


class TestAStoredKeySurvivesAKeychain:
    """A key saved on a keyring-less box must not vanish when one appears.

    The reported flow: on a headless Ubuntu box setup offered the plaintext
    file, the person answered yes, and the key was written with its consent
    marker. Later a keyring package was installed (no Secret Service behind
    it, so still no usable keychain). ``onit setup --show`` then listed every
    key as "not set" -- the key was in the file, and every read was gated on
    the *write* opt-in (the env var), which that box never had. A keychain
    becoming available changes where new secrets go; it must not hide one
    already stored.
    """

    def _box(self, monkeypatch, tmp_path, keychain: bool):
        monkeypatch.setattr(setup_mod, "KEYRING_AVAILABLE", keychain)
        monkeypatch.setattr(setup_mod, "_keyring_usable", lambda: keychain)
        monkeypatch.setattr(setup_mod, "_SECRETS_PATH", tmp_path / "secrets.yaml")
        monkeypatch.delenv("ONIT_ALLOW_FILE_SECRETS", raising=False)
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)

    def _consented_file(self, tmp_path, body="github_token: ghp-x\n"):
        (tmp_path / "secrets.yaml").write_text("_allow_file_secrets: true\n" + body)

    def test_a_consented_key_is_read_with_no_env_var(self, monkeypatch, tmp_path):
        self._box(monkeypatch, tmp_path, keychain=False)
        self._consented_file(tmp_path)
        assert setup_mod._file_secrets_readable() is True
        assert setup_mod.get_secret("github_token") == "ghp-x"

    def test_a_consented_key_is_still_read_when_a_keychain_appears(self, monkeypatch, tmp_path):
        """The regression: installing keyring made the stored key disappear."""
        self._box(monkeypatch, tmp_path, keychain=True)
        self._consented_file(tmp_path)
        assert setup_mod.get_secret("github_token") == "ghp-x"

    def test_show_lists_a_consented_key_with_a_keychain_present(self, monkeypatch, tmp_path):
        self._box(monkeypatch, tmp_path, keychain=True)
        self._consented_file(tmp_path)
        assert setup_mod._file_secrets_names() == ["github_token"]

    def test_an_endpoint_key_in_the_file_still_authenticates(self, monkeypatch, tmp_path):
        self._box(monkeypatch, tmp_path, keychain=True)
        self._consented_file(tmp_path, "endpoint_key:https://utak.ai/v1: sk-1\n")
        assert setup_mod.get_endpoint_key("https://utak.ai/v1") == "sk-1"

    def test_the_marker_alone_does_not_authorize_new_writes(self, monkeypatch, tmp_path):
        """Reading is wider; writing still needs the env var or a fresh yes."""
        self._box(monkeypatch, tmp_path, keychain=True)
        self._consented_file(tmp_path)
        assert setup_mod._file_secrets_allowed() is False

    def test_an_unmarked_file_stays_invisible(self, monkeypatch, tmp_path):
        self._box(monkeypatch, tmp_path, keychain=True)
        (tmp_path / "secrets.yaml").write_text("github_token: ghp-x\n")
        assert setup_mod._file_secrets_readable() is False
        assert setup_mod.get_secret("github_token") is None
        assert setup_mod._file_secrets_names() == []

    def test_delete_reaches_a_consented_file(self, monkeypatch, tmp_path):
        """'-' at the prompt must clear the copy the tool is reading."""
        self._box(monkeypatch, tmp_path, keychain=True)
        self._consented_file(tmp_path)
        setup_mod.delete_secret("github_token")
        assert setup_mod.get_secret("github_token") is None
        assert "github_token" not in (tmp_path / "secrets.yaml").read_text()

    def test_show_names_where_secrets_are_stored(self, monkeypatch, tmp_path, capsys):
        self._box(monkeypatch, tmp_path, keychain=False)
        self._consented_file(tmp_path)
        monkeypatch.setattr(setup_mod, "_load_config", lambda: {})
        setup_mod.show_config()
        out = capsys.readouterr().out
        assert "Secrets are stored in" in out
        assert str(tmp_path / "secrets.yaml") in out

    def test_show_says_nothing_is_stored_yet(self, monkeypatch, tmp_path, capsys):
        self._box(monkeypatch, tmp_path, keychain=False)
        monkeypatch.setattr(setup_mod, "_load_config", lambda: {})
        setup_mod.show_config()
        out = capsys.readouterr().out
        assert "nowhere yet" in out and "--doctor" in out

    def test_the_doctor_reports_what_the_file_holds(self, monkeypatch, tmp_path, capsys):
        self._box(monkeypatch, tmp_path, keychain=False)
        self._consented_file(tmp_path)
        setup_mod.run_doctor()
        out = capsys.readouterr().out
        assert "secrets in file   1 (consent marker: yes)" in out
        assert "file readable     yes" in out

    def test_the_doctor_flags_an_unreadable_file(self, monkeypatch, tmp_path, capsys):
        self._box(monkeypatch, tmp_path, keychain=False)
        (tmp_path / "secrets.yaml").write_text("github_token: ghp-x\n")
        setup_mod.run_doctor()
        out = capsys.readouterr().out
        assert "consent marker: no" in out
        assert "file readable     NO" in out
        assert "ONIT_ALLOW_FILE_SECRETS=1" in out


class TestTheShortKeychainHint:
    """A box missing only the daemon must not be told to install packages again.

    The reported loop: the wizard printed a four-step guide whose first step
    was ``sudo apt install ...``, on a box where those packages were already
    installed and the only missing piece was a running Secret Service. The
    person ran the same apt command again, nothing changed, and the advice
    read as broken.
    """

    def _box(self, monkeypatch, keychain=True, daemon=True, secretstorage=True, reachable=False):
        # ``keychain`` is the *usable* keychain, not whether the package
        # imports: "Python complete, daemon present" is a box with keyring
        # installed and no daemon answering. Passing False here means the
        # package is missing, which is a different hint.
        monkeypatch.setattr(setup_mod, "KEYRING_AVAILABLE", True)
        monkeypatch.setattr(setup_mod, "_keyring_usable", lambda: keychain)
        monkeypatch.setattr(setup_mod, "_gnome_keyring_daemon_present", lambda: daemon)
        monkeypatch.setattr(setup_mod, "_secretstorage_importable", lambda: secretstorage)
        # "Python complete, daemon present" is only the daemon case when the
        # daemon is not answering; a reachable Secret Service that still fails
        # is a different box with a different next step.
        monkeypatch.setattr(setup_mod, "_secret_service_reachable", lambda: reachable)

    def test_python_complete_and_daemon_present_names_only_the_start(self, monkeypatch):
        self._box(monkeypatch)
        hint = setup_mod._keychain_short_hint()
        assert "sudo apt install" not in hint
        assert "dbus-run-session" in hint

    def test_a_missing_daemon_binary_names_apt_for_it(self, monkeypatch):
        self._box(monkeypatch, daemon=False)
        hint = setup_mod._keychain_short_hint()
        assert "sudo apt install gnome-keyring" in hint
        assert "dbus-run-session" in hint

    def test_a_missing_binding_falls_back_to_the_full_guide(self, monkeypatch):
        self._box(monkeypatch, secretstorage=False)
        hint = setup_mod._keychain_short_hint()
        assert "Full" not in hint
        assert "1. Install the Secret Service backend" in hint

    def test_the_wizard_prints_the_short_hint(self, monkeypatch, tmp_path, capsys):
        self._box(monkeypatch)
        monkeypatch.setattr(setup_mod, "_SECRETS_PATH", tmp_path / "secrets.yaml")
        monkeypatch.delenv("ONIT_ALLOW_FILE_SECRETS", raising=False)
        monkeypatch.setattr(setup_mod, "_keychain_diagnosis", lambda: "no daemon")
        # Stop the wizard right after the warning, before it prompts.
        monkeypatch.setattr(setup_mod, "_edit_endpoints", lambda cfg: None)
        monkeypatch.setattr(setup_mod, "_prompt_settings", lambda cfg, s: None)
        monkeypatch.setattr(setup_mod, "_prompt_secrets", lambda *a, **k: None)
        monkeypatch.setattr(setup_mod, "_save_config", lambda cfg: None)
        monkeypatch.setattr("builtins.input", lambda prompt="": "")
        # ``run_setup`` reads ``_keyring_usable`` directly -- the public
        # ``keyring_usable`` wrapper is for reporting callers, not the wizard's
        # gate -- so the patch has to sit on the name the wizard asks.
        monkeypatch.setattr(setup_mod, "_keyring_usable", lambda: False)
        setup_mod.run_setup()
        err = capsys.readouterr().err
        assert "Warning: no usable OS keychain." in err
        assert "sudo apt install gnome-keyring libsecret-1-0 python3-secretstorage" not in err


class TestSecretStorageFailure:
    """A headless box with no keychain must not kill the wizard.

    The reported crash: keyring's backend detection fails at runtime
    (``ModuleNotFoundError: No module named 'keyrings'``), store_secret
    refuses, and the RuntimeError propagated out of the endpoint editor --
    the whole setup died mid-prompt and every answer typed so far was lost.
    The fix is a typed error plus a reporting wrapper: the wizard prints the
    fix instructions and continues.
    """

    def _no_keychain(self, monkeypatch, tmp_path):
        monkeypatch.setattr(setup_mod, "KEYRING_AVAILABLE", False)
        monkeypatch.setattr(setup_mod, "_SECRETS_PATH", tmp_path / "secrets.yaml")
        monkeypatch.delenv("ONIT_ALLOW_FILE_SECRETS", raising=False)

    def test_store_secret_raises_the_typed_error(self, monkeypatch, tmp_path):
        self._no_keychain(monkeypatch, tmp_path)
        with pytest.raises(setup_mod.SecretStorageError):
            setup_mod.store_secret("github_token", "ghp-x")

    def test_the_error_is_a_runtime_error(self):
        """Callers that only catch RuntimeError keep working."""
        assert issubclass(setup_mod.SecretStorageError, RuntimeError)

    def test_consent_is_asked_before_the_key_is_typed(self, monkeypatch, tmp_path, capsys):
        """The reported flow: a key typed on a keyring-less Ubuntu box.

        The offer used to come *after* the key prompt, so a bare Enter at
        it -- the reflex answer at every other prompt here -- meant no, and
        the key was dropped with the run looking broken. Consent now comes
        first: y stores the key typed next, and the key prompt is reached.
        """
        self._no_keychain(monkeypatch, tmp_path)
        monkeypatch.setattr(setup_mod.sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr("builtins.input", lambda prompt="": "y")
        monkeypatch.setattr(setup_mod.getpass, "getpass", lambda prompt="": "sk-typed")
        value = setup_mod._read_secret("    API key [not set]: ", "endpoint_key:https://utak.ai/v1")
        assert value == "sk-typed"
        assert setup_mod.get_endpoint_key("https://utak.ai/v1") == "sk-typed"
        err = capsys.readouterr().err
        assert "Store 'endpoint_key:https://utak.ai/v1'" in err
        assert "Stored in" in err

    def test_a_no_at_the_consent_prompt_never_asks_for_the_key(self, monkeypatch, tmp_path, capsys):
        """Declining skips the key prompt, so nothing typed is thrown away."""
        self._no_keychain(monkeypatch, tmp_path)
        monkeypatch.setattr(setup_mod.sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr("builtins.input", lambda prompt="": "")
        asked = []
        monkeypatch.setattr(
            setup_mod.getpass, "getpass", lambda prompt="": asked.append(prompt) or "sk-typed"
        )
        assert setup_mod._read_secret("    API key [not set]: ", "github_token") == ""
        assert asked == []
        assert not (tmp_path / "secrets.yaml").exists()
        assert "no key was asked for" in capsys.readouterr().err

    def test_the_endpoint_editor_stores_the_key_on_a_yes(self, monkeypatch, tmp_path):
        """End to end through the editor: e 1, y, key -- the key is saved."""
        self._no_keychain(monkeypatch, tmp_path)
        monkeypatch.setattr(setup_mod.sys.stdin, "isatty", lambda: True)
        cfg: dict = {}
        # Script order: URL, then the consent question (asked before the key
        # prompt), then model, name, priority.
        _drive_editor(cfg, ["https://utak.ai/v1", "y", "m1", "", ""], keys=["sk-secret"])
        assert cfg["serving"]["host"] == "https://utak.ai/v1"
        assert setup_mod.get_endpoint_key("https://utak.ai/v1") == "sk-secret"

    def test_the_integrations_prompt_stores_the_key_on_a_yes(self, monkeypatch, tmp_path):
        self._no_keychain(monkeypatch, tmp_path)
        monkeypatch.setattr(setup_mod.sys.stdin, "isatty", lambda: True)
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        monkeypatch.setattr("builtins.input", lambda prompt="": "y")
        monkeypatch.setattr(setup_mod.getpass, "getpass", lambda prompt="": "ghp-secret")
        setup_mod._prompt_secrets([("github_token", "GitHub token", "GITHUB_TOKEN")])
        assert setup_mod.get_secret("github_token") == "ghp-secret"

    def test_an_opted_in_file_needs_no_question(self, monkeypatch, tmp_path, capsys):
        """With the opt-in on, the key prompt is a plain read -- no offer."""
        self._no_keychain(monkeypatch, tmp_path)
        monkeypatch.setenv("ONIT_ALLOW_FILE_SECRETS", "1")
        monkeypatch.setattr(setup_mod.sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr(
            "builtins.input", lambda prompt="": pytest.fail("consent must not be asked")
        )
        monkeypatch.setattr(setup_mod.getpass, "getpass", lambda prompt="": "ghp-x")
        assert setup_mod._read_secret("  GitHub token [not set]: ", "github_token") == "ghp-x"
        # The read itself writes nothing -- the caller's store does, and with
        # the opt-in on that store is the file. get_secret checks the mapped
        # env var first, so read the file directly.
        setup_mod.store_secret("github_token", "ghp-x")
        assert setup_mod._file_get_secret("github_token") == "ghp-x"

    def test_try_store_offers_the_file_fallback_and_stores_on_yes(
        self, monkeypatch, tmp_path, capsys
    ):
        """On a keyring-less tty, setup offers the file fallback in-run.

        The earlier fix only printed 're-run setup with the env var' -- on a
        headless box that still meant losing the key just typed. Now a yes
        at the prompt stores it immediately, writes the consent marker, and
        the key is readable in later runs with no env var exported.
        """
        self._no_keychain(monkeypatch, tmp_path)
        monkeypatch.setattr(setup_mod.sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr("builtins.input", lambda: "y")
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        assert setup_mod._try_store_secret("github_token", "ghp-x", "GitHub token") is True
        err = capsys.readouterr().err
        assert "Store 'github_token'" in err
        assert "Stored in" in err
        # Consent travels with the file: reads work with no env var.
        assert setup_mod._file_secrets_readable() is True
        assert setup_mod.get_secret("github_token") == "ghp-x"
        # ...while the door for new writes stays shut after this run.
        assert setup_mod._file_secrets_allowed() is False
        # The marker is bookkeeping, not a secret: never surfaced in the UI.
        assert setup_mod._file_secrets_names() == ["github_token"]

    def test_try_store_falls_back_to_rerun_advice_on_no(self, monkeypatch, tmp_path, capsys):
        """Declining the offer leaves nothing stored and names the re-run."""
        self._no_keychain(monkeypatch, tmp_path)
        monkeypatch.setattr(setup_mod.sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr("builtins.input", lambda: "n")
        assert setup_mod._try_store_secret("github_token", "ghp-x", "GitHub token") is False
        err = capsys.readouterr().err
        assert "Not stored" in err
        assert "Fastest fix" in err
        assert not (tmp_path / "secrets.yaml").exists()

    def test_non_interactive_run_skips_the_offer(self, monkeypatch, tmp_path, capsys):
        """A piped stdin cannot answer -- report the re-run options instead."""
        self._no_keychain(monkeypatch, tmp_path)
        monkeypatch.setattr(setup_mod.sys.stdin, "isatty", lambda: False)
        assert setup_mod._try_store_secret("github_token", "ghp-x", "GitHub token") is False
        err = capsys.readouterr().err
        assert "Fastest fix" in err
        assert not (tmp_path / "secrets.yaml").exists()

    def test_try_store_reports_instead_of_raising(self, monkeypatch, tmp_path, capsys):
        self._no_keychain(monkeypatch, tmp_path)
        assert setup_mod._try_store_secret("github_token", "ghp-x", "GitHub token") is False
        err = capsys.readouterr().err
        assert "Could not store the GitHub token" in err
        assert "ONIT_ALLOW_FILE_SECRETS" in err
        # The fast path for a keyring-less box is named before the generic
        # list, with the exact file it would write.
        assert "Fastest fix" in err
        assert str(tmp_path / "secrets.yaml") in err
        # The tail line must point at the numbered list, not at the
        # fast-path line itself -- the numbered options live in the
        # exception text above it.
        assert "numbered options above" in err
        assert not (tmp_path / "secrets.yaml").exists()

    def test_try_store_returns_true_when_it_stores(self, monkeypatch, tmp_path):
        self._no_keychain(monkeypatch, tmp_path)
        monkeypatch.setenv("ONIT_ALLOW_FILE_SECRETS", "1")
        # get_secret prefers the env var; clear the mapped one so the stored
        # file value is what comes back.
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        assert setup_mod._try_store_secret("github_token", "ghp-x", "GitHub token") is True
        assert setup_mod.get_secret("github_token") == "ghp-x"

    def test_endpoint_editor_survives_a_failed_key_store(self, monkeypatch, tmp_path, capsys):
        """The exact reported flow: add an endpoint, type a key, storage
        refuses. The endpoint must still be added and the wizard must keep
        going -- the key is the only thing lost."""
        self._no_keychain(monkeypatch, tmp_path)
        cfg: dict = {}
        # Script order per _prompt_entry: URL, model, name, priority; the
        # key prompt reads through getpass. One endpoint stays in the plain
        # serving.host shape, so read that.
        _drive_editor(cfg, ["https://utak.ai/v1", "m1", "", ""], keys=["sk-secret"])
        assert cfg["serving"]["host"] == "https://utak.ai/v1"
        err = capsys.readouterr().err
        assert "Could not store the API key" in err
        assert setup_mod.get_endpoint_key("https://utak.ai/v1") is None

    def test_prompt_names_a_file_fallback_key_already_in_use(self, monkeypatch, tmp_path, capsys):
        """The hint said 'not set' while a legacy key sat in the 0600 file.

        get_secret never reads the file without the opt-in, so the wizard
        could not see it -- but the endpoint authenticating with it means
        the store failure below is the only thing hiding a working key.
        The note must name the file so re-running with the opt-in finds it.
        """
        self._no_keychain(monkeypatch, tmp_path)
        # get_secret falls through to _file_get_secret only when the opt-in
        # is on; with it off the file is invisible by design (see
        # TestFileSecretsOptIn), so the note can only fire for a key the
        # endpoint is genuinely reading.
        monkeypatch.setenv("ONIT_ALLOW_FILE_SECRETS", "1")
        monkeypatch.setattr(
            setup_mod,
            "_file_get_secret",
            lambda key: "sk-legacy" if key == "vllm_api_key" else None,
        )
        # A blank key answer keeps whatever is stored; no store is attempted.
        monkeypatch.setattr(setup_mod.getpass, "getpass", lambda prompt="": "")
        setup_mod._prompt_endpoint_key("http://localhost:8000/v1", None)
        out = capsys.readouterr()
        assert "already authenticating with the 'vllm_api_key' secret" in out.out
        assert str(tmp_path / "secrets.yaml") in out.out

    def test_integrations_prompt_survives_a_failed_store(self, monkeypatch, tmp_path, capsys):
        self._no_keychain(monkeypatch, tmp_path)
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        monkeypatch.setattr(setup_mod.getpass, "getpass", lambda prompt="": "ghp-secret")
        setup_mod._prompt_secrets([("github_token", "GitHub token", "GITHUB_TOKEN")])
        err = capsys.readouterr().err
        assert "Could not store the GitHub token" in err
        assert setup_mod.get_secret("github_token") is None


class TestKeychainDiagnosis:
    """The warning must say *which* piece is missing, not just that one is.

    The reported loop: ``sudo apt install gnome-keyring libsecret-1-0`` and
    ``pip install keyring`` both ran on Ubuntu and setup still said "no OS
    keychain available". That sentence is true for three unrelated faults --
    no keyring package, no libsecret binding, no D-Bus session -- and the fix
    differs for each, so a person who installed the named packages had no way
    to tell what was still wrong.
    """

    def _reset(self, monkeypatch):
        monkeypatch.setattr(setup_mod, "_KEYCHAIN_DIAGNOSED", False)
        monkeypatch.setattr(setup_mod, "_KEYCHAIN_DIAGNOSIS", "")

    def test_missing_keyring_package_is_named(self, monkeypatch):
        self._reset(monkeypatch)
        monkeypatch.setattr(setup_mod, "KEYRING_AVAILABLE", False)
        text = setup_mod._keychain_diagnosis()
        assert "keyring" in text and "not installed" in text

    def test_fail_backend_names_the_libsecret_binding(self, monkeypatch):
        """The Ubuntu case: keyring imports, backend is keyring.backends.fail."""
        self._reset(monkeypatch)
        monkeypatch.setattr(setup_mod, "KEYRING_AVAILABLE", True)

        class Keyring:
            pass

        Keyring.__module__ = "keyring.backends.fail"
        monkeypatch.setattr(setup_mod, "_keyring_backend", lambda: Keyring())
        monkeypatch.setattr(setup_mod, "_keyring_usable", lambda: False)
        monkeypatch.setattr(setup_mod.sys, "platform", "linux")
        text = setup_mod._keychain_diagnosis()
        assert "libsecret" in text
        assert "secretstorage" in text

    def test_no_diagnosis_when_a_keychain_works(self, monkeypatch):
        self._reset(monkeypatch)
        monkeypatch.setattr(setup_mod, "_keyring_usable", lambda: True)
        assert setup_mod._keychain_diagnosis() == ""

    def test_the_hint_names_the_secretstorage_package(self):
        """libsecret-1-0 alone is not enough: the Python binding is separate."""
        hint = setup_mod._keychain_setup_hint()
        assert "python3-secretstorage" in hint
        assert "python3-keyring" in hint

    def test_the_hint_installs_with_apt_not_pip(self):
        """Ubuntu 23.04+ refuses ``pip install`` with externally-managed-environment.

        The reported loop: the hint said ``pip install keyring secretstorage``,
        that exited with PEP 668 and installed nothing, so the next run failed
        identically. Every install line in the hint must be apt.
        """
        hint = setup_mod._keychain_setup_hint()
        install_lines = [ln for ln in hint.splitlines() if "install" in ln]
        assert install_lines
        for line in install_lines:
            assert "pip install" not in line, line
            assert "apt install" in line, line

    def test_the_hint_starts_the_daemon_under_dbus(self):
        """A daemon started without a D-Bus session is the SSH failure mode."""
        hint = setup_mod._keychain_setup_hint()
        assert "dbus-run-session" in hint
        assert "gnome-keyring-daemon --start --unlock" in hint


class TestKeychainProbe:
    """A backend that exists is not a backend that works.

    The reported box: keyring and secretstorage both installed, a D-Bus
    session present, ``dbus-run-session -- bash -c 'echo -n "$KEYRING_PASSWORD"
    | gnome-keyring-daemon --unlock --components=secrets && onit setup'`` run
    -- and setup still said "the keyring backend None cannot store a secret".
    Two faults, both here: the probe trusted ``get_keyring()`` instead of
    storing a secret, and the start command never exported the daemon's
    environment, so the daemon it started was not the one setup talked to.
    """

    def _reset(self, monkeypatch):
        monkeypatch.setattr(setup_mod, "_KEYRING_PROBED", False)
        monkeypatch.setattr(setup_mod, "_KEYRING_USABLE", False)
        monkeypatch.setattr(setup_mod, "_KEYRING_PROBE_REASON", "")
        monkeypatch.setattr(setup_mod, "_KEYCHAIN_DIAGNOSED", False)
        monkeypatch.setattr(setup_mod, "_KEYCHAIN_DIAGNOSIS", "")
        monkeypatch.setattr(setup_mod, "KEYRING_AVAILABLE", True)

    def test_a_round_trip_that_works_is_usable(self, monkeypatch):
        self._reset(monkeypatch)
        store = {}

        class FakeKeyring:
            def set_password(self, service, user, value):
                store[(service, user)] = value

            def get_password(self, service, user):
                return store.get((service, user))

            def delete_password(self, service, user):
                store.pop((service, user), None)

        fake = FakeKeyring()
        monkeypatch.setitem(sys.modules, "keyring", fake)
        monkeypatch.setattr(setup_mod, "_keyring_backend", lambda: fake)
        assert setup_mod._keyring_usable() is True
        assert store == {}, "the probe must delete what it wrote"

    def test_the_probe_never_writes_under_the_real_service_name(self, monkeypatch):
        """A half-working keychain must not gain a stray 'probe' credential."""
        self._reset(monkeypatch)
        seen = []

        class FakeKeyring:
            def set_password(self, service, user, value):
                seen.append(service)

            def get_password(self, service, user):
                return "x"

            def delete_password(self, service, user):
                pass

        fake = FakeKeyring()
        monkeypatch.setitem(sys.modules, "keyring", fake)
        monkeypatch.setattr(setup_mod, "_keyring_backend", lambda: fake)
        setup_mod._keychain_probe()
        assert seen and all(s != setup_mod.SERVICE_NAME for s in seen)

    def test_a_store_that_raises_is_not_usable(self, monkeypatch):
        """The Secret Service backend builds fine with no daemon and raises here."""
        self._reset(monkeypatch)

        class FakeKeyring:
            def set_password(self, service, user, value):
                raise RuntimeError("Failed to open DBus session")

            def get_password(self, service, user):
                return None

            def delete_password(self, service, user):
                pass

        fake = FakeKeyring()
        monkeypatch.setitem(sys.modules, "keyring", fake)
        monkeypatch.setattr(setup_mod, "_keyring_backend", lambda: fake)
        assert setup_mod._keyring_usable() is False
        assert "D-Bus" in setup_mod._KEYRING_PROBE_REASON

    def test_the_diagnosis_quotes_the_probe_not_a_guess(self, monkeypatch):
        self._reset(monkeypatch)
        monkeypatch.setattr(setup_mod, "_keyring_backend", lambda: object())
        monkeypatch.setattr(
            setup_mod,
            "_keychain_probe",
            lambda: (False, "the Secret Service is running but has no unlocked collection"),
        )
        text = setup_mod._keychain_diagnosis()
        assert "unlocked collection" in text

    def test_a_secret_that_does_not_come_back_is_not_usable(self, monkeypatch):
        self._reset(monkeypatch)

        class FakeKeyring:
            def set_password(self, service, user, value):
                pass

            def get_password(self, service, user):
                return None

            def delete_password(self, service, user):
                pass

        fake = FakeKeyring()
        monkeypatch.setitem(sys.modules, "keyring", fake)
        monkeypatch.setattr(setup_mod, "_keyring_backend", lambda: fake)
        ok, reason = setup_mod._keychain_probe()
        assert ok is False
        assert "did not return it" in reason

    def test_the_start_command_exports_the_daemon_environment(self):
        """``echo | daemon && onit`` leaves GNOME_KEYRING_CONTROL unset.

        Without the eval, setup talks to a daemon that is not there and
        reports no backend -- the failure that looked like a missing package.
        """
        cmd = setup_mod._keyring_start_command()
        assert "eval" in cmd
        assert "--start" in cmd
        # --replace is incompatible with --start: the daemon refuses the
        # combination (seen on the reported box as
        # "gnome-keyring-daemon: The --replace option is incompatible
        # with --start").
        assert "--replace" not in cmd
        # the hint wraps the command in single quotes; escaped quotes around
        # $KEYRING_PASSWORD ship literal double quotes as the password
        assert '\\"$KEYRING_PASSWORD\\"' not in cmd.replace("\\\\", "\\")
        assert '"$KEYRING_PASSWORD"' in cmd
        assert cmd.index("eval") < cmd.index("onit setup")

    def test_the_hint_does_not_use_the_pipe_form(self):
        hint = setup_mod._keychain_setup_hint()
        assert "gnome-keyring-daemon --unlock --components=secrets && onit setup" not in hint
        assert "eval" in hint


class TestPartialSecretstorage:
    """``No module named 'keyrings'`` -- one broken import, four misleading rows.

    The reported box printed ``keyring backend Keyring``, ``backend module
    keyring.backends.SecretService``, ``secretstorage importable``, ``Secret
    Service not reachable`` and ``store + read back FAILED -- No module named
    'keyrings'``. Nothing is called ``keyrings``: keyring's SecretService
    module guards ``import secretstorage`` in a try/except and then runs
    anyway, so a binding that half-imports yields a backend that names itself
    correctly and cannot store a byte. The probe must say which module is
    missing, and must not trust the backend discovery picked.
    """

    def _reset(self, monkeypatch):
        monkeypatch.setattr(setup_mod, "_KEYRING_PROBED", False)
        monkeypatch.setattr(setup_mod, "_KEYRING_USABLE", False)
        monkeypatch.setattr(setup_mod, "_KEYRING_PROBE_REASON", "")
        monkeypatch.setattr(setup_mod, "KEYRING_AVAILABLE", True)

    def test_the_reason_names_the_binding_not_the_phantom_module(self, monkeypatch):
        self._reset(monkeypatch)

        class BrokenBackend:
            def set_password(self, service, user, value):
                raise ModuleNotFoundError("No module named 'keyrings'")

            def get_password(self, service, user):
                return None

            def delete_password(self, service, user):
                pass

        monkeypatch.setattr(setup_mod, "_keyring_backend", lambda: BrokenBackend())
        ok, reason = setup_mod._keychain_probe()
        assert ok is False
        assert "keyrings" not in reason, "the phantom module is not what to install"
        assert "secretstorage" in reason

    def test_a_missing_module_is_named(self, monkeypatch):
        self._reset(monkeypatch)
        reason = setup_mod._describe_keyring_error(
            ModuleNotFoundError("No module named 'secretstorage'")
        )
        assert "secretstorage" in reason
        assert "No module named" not in reason

    def test_the_probe_does_not_trust_the_discovered_backend(self, monkeypatch):
        """Discovery picked a backend that cannot work; the probe must notice."""
        self._reset(monkeypatch)
        store = {}

        class GoodBackend:
            def set_password(self, service, user, value):
                store[(service, user)] = value

            def get_password(self, service, user):
                return store.get((service, user))

            def delete_password(self, service, user):
                store.pop((service, user), None)

        class BrokenModule:
            def set_password(self, *a):
                raise ModuleNotFoundError("No module named 'keyrings'")

            get_password = delete_password = set_password

        monkeypatch.setitem(sys.modules, "keyring", BrokenModule())
        monkeypatch.setattr(setup_mod, "_keyring_backend", lambda: GoodBackend())
        ok, reason = setup_mod._keychain_probe()
        assert ok is False, "the module-level path is what the wizard uses"
        assert "secretstorage" in reason

    def test_a_partial_binding_is_not_importable(self, monkeypatch):
        """``import secretstorage`` alone succeeds on a partial install."""
        monkeypatch.setitem(sys.modules, "secretstorage", object())
        monkeypatch.setitem(sys.modules, "secretstorage.exceptions", None)
        assert setup_mod._secretstorage_importable() is False

    def test_the_short_hint_names_the_python_side_first(self, monkeypatch):
        """Starting a daemon cannot fix a missing binding."""
        monkeypatch.setattr(setup_mod, "KEYRING_AVAILABLE", True)
        monkeypatch.setattr(setup_mod, "_secretstorage_importable", lambda: False)
        hint = setup_mod._keychain_short_hint()
        assert "pip install secretstorage keyring" in hint or "secretstorage" in hint
        assert "dbus-run-session" not in hint.split("secretstorage")[0]


class TestDoctor:
    """``onit setup --doctor`` answers the question without the wizard."""

    def _no_keychain(self, monkeypatch, tmp_path):
        monkeypatch.setattr(setup_mod, "_KEYCHAIN_DIAGNOSED", False)
        monkeypatch.setattr(setup_mod, "_KEYCHAIN_DIAGNOSIS", "")
        monkeypatch.setattr(setup_mod, "KEYRING_AVAILABLE", False)
        monkeypatch.setattr(setup_mod, "_keyring_usable", lambda: False)
        monkeypatch.setattr(setup_mod, "_SECRETS_PATH", tmp_path / "secrets.yaml")
        monkeypatch.delenv("ONIT_ALLOW_FILE_SECRETS", raising=False)
        monkeypatch.delenv("DBUS_SESSION_BUS_ADDRESS", raising=False)

    def test_reports_failure_and_the_fix(self, monkeypatch, tmp_path, capsys):
        self._no_keychain(monkeypatch, tmp_path)
        assert setup_mod.run_doctor() is False
        out = capsys.readouterr().out
        assert "No usable keychain" in out
        assert "dbus-run-session" in out
        assert "python3-secretstorage" in out

    def test_reports_success_with_a_keychain(self, monkeypatch, tmp_path, capsys):
        self._no_keychain(monkeypatch, tmp_path)
        monkeypatch.setattr(setup_mod, "KEYRING_AVAILABLE", True)
        monkeypatch.setattr(setup_mod, "_keyring_usable", lambda: True)
        monkeypatch.setattr(setup_mod, "_keyring_backend", lambda: object())
        assert setup_mod.run_doctor() is True
        assert "OK: a keychain backend can store secrets here." in capsys.readouterr().out

    def test_changes_nothing(self, monkeypatch, tmp_path, capsys):
        self._no_keychain(monkeypatch, tmp_path)
        setup_mod.run_doctor()
        capsys.readouterr()
        assert not (tmp_path / "secrets.yaml").exists()

    def test_reports_whether_pip_can_install_here(self, monkeypatch, tmp_path, capsys):
        """The doctor must say pip is blocked before anyone tries it again."""
        self._no_keychain(monkeypatch, tmp_path)
        monkeypatch.setattr(
            setup_mod, "_pip_install_usable", lambda: "NO (externally managed -- use apt)"
        )
        setup_mod.run_doctor()
        out = capsys.readouterr().out
        assert "pip usable" in out
        assert "externally managed" in out


class TestLockedCollection:
    """A running daemon with a locked collection is not 'no Secret Service'.

    The reported box: the store + read back row said ``the Secret Service is
    running but has no unlocked collection`` while the doctor body three
    lines below said ``no Secret Service answered on it``. Both rows were
    about the same daemon, and one of them was wrong -- a locked collection
    is unlocked with --unlock, not fixed by installing anything, so the
    wrong row sent the person back to steps that could never apply.
    """

    def _locked_box(self, monkeypatch, tmp_path):
        monkeypatch.setattr(setup_mod, "_KEYRING_PROBED", False)
        monkeypatch.setattr(setup_mod, "_KEYRING_USABLE", False)
        monkeypatch.setattr(setup_mod, "_KEYRING_PROBE_REASON", "")
        monkeypatch.setattr(setup_mod, "_KEYCHAIN_DIAGNOSED", False)
        monkeypatch.setattr(setup_mod, "_KEYCHAIN_DIAGNOSIS", "")
        monkeypatch.setattr(setup_mod, "KEYRING_AVAILABLE", True)
        monkeypatch.setattr(
            setup_mod,
            "_keyring_backend",
            lambda: type("B", (), {"__module__": "keyring.backends.SecretService"})(),
        )
        monkeypatch.setattr(setup_mod, "_keyring_usable", lambda: False)
        monkeypatch.setattr(setup_mod, "_SECRETS_PATH", tmp_path / "secrets.yaml")
        monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/0/bus")
        monkeypatch.setattr(setup_mod, "_gnome_keyring_daemon_present", lambda: True)
        monkeypatch.setattr(setup_mod, "_secretstorage_importable", lambda: True)
        monkeypatch.setattr(setup_mod, "_secret_service_present", lambda: True)
        monkeypatch.setattr(setup_mod, "_secret_service_reachable", lambda: False)

    def test_the_probe_reason_is_not_contradicted(self, monkeypatch, tmp_path, capsys):
        """The body must say 'locked' where the probe already said it."""
        self._locked_box(monkeypatch, tmp_path)
        setup_mod._KEYRING_PROBE_REASON = (
            "the Secret Service is running but has no unlocked collection"
        )
        setup_mod._KEYCHAIN_DIAGNOSED = True
        setup_mod._KEYCHAIN_DIAGNOSIS = setup_mod._KEYRING_PROBE_REASON
        assert setup_mod.run_doctor() is False
        out = capsys.readouterr().out
        assert "locked" in out
        assert "no Secret Service answered" not in out

    def test_the_short_hint_unlocks_not_installs(self, monkeypatch):
        self._locked_box(monkeypatch, __import__("pathlib").Path("/tmp"))
        setup_mod._KEYRING_PROBE_REASON = (
            "the Secret Service is running but has no unlocked collection"
        )
        setup_mod._KEYCHAIN_DIAGNOSED = True
        setup_mod._KEYCHAIN_DIAGNOSIS = setup_mod._KEYRING_PROBE_REASON
        hint = setup_mod._keychain_short_hint()
        assert "--unlock" in hint
        assert "apt install" not in hint

    def test_a_reachable_service_says_reachable_not_locked(self, monkeypatch, tmp_path, capsys):
        self._locked_box(monkeypatch, tmp_path)
        monkeypatch.setattr(setup_mod, "_secret_service_reachable", lambda: True)
        # Stub the row's own probe: the doctor must show 'reachable' when an
        # unlocked collection answers, never the locked wording.
        monkeypatch.setattr(setup_mod, "secretstorage", None, raising=False)
        setup_mod.run_doctor()
        out = capsys.readouterr().out
        assert "running, collection locked" not in out or "reachable" in out


class TestPipInstallUsable:
    """PEP 668: on Ubuntu 23.04+ the system Python refuses pip installs."""

    def test_a_venv_interpreter_is_pip_usable(self, monkeypatch):
        monkeypatch.setattr(setup_mod.sys, "platform", "linux")
        monkeypatch.setattr(
            setup_mod.sysconfig, "get_path", lambda name: "/home/rowel/venv/lib/python3.12"
        )
        assert setup_mod._pip_install_usable() == "yes"

    def test_an_externally_managed_system_python_is_not(self, monkeypatch, tmp_path):
        monkeypatch.setattr(setup_mod.sys, "platform", "linux")
        monkeypatch.setattr(setup_mod.sysconfig, "get_path", lambda name: str(tmp_path))
        (tmp_path / "EXTERNALLY-MANAGED").write_text("")
        assert setup_mod._pip_install_usable().startswith("NO")

    def test_a_plain_system_python_is_pip_usable(self, monkeypatch, tmp_path):
        monkeypatch.setattr(setup_mod.sys, "platform", "linux")
        monkeypatch.setattr(setup_mod.sysconfig, "get_path", lambda name: str(tmp_path))
        assert setup_mod._pip_install_usable() == "yes"

    def test_non_linux_is_pip_usable(self, monkeypatch):
        monkeypatch.setattr(setup_mod.sys, "platform", "darwin")
        assert setup_mod._pip_install_usable() == "yes"


class TestVenvKeychain:
    """A venv needs pip; apt installs where a venv never looks.

    The failing box: ``/home/rowel/.venv/bin/python``, ``keyring`` installed
    by pip, ``secretstorage`` absent, so ``keyring.get_keyring()`` returns
    None. The old hint said ``sudo apt install python3-keyring``, which lands
    in ``/usr/lib/python3/dist-packages`` -- invisible to that venv -- so the
    person installs, re-runs, and sees the identical failure.
    """

    def _venv(self, monkeypatch, *, secretstorage=False):
        monkeypatch.setattr(setup_mod, "_interpreter_is_venv", lambda: True)
        monkeypatch.setattr(setup_mod, "_secretstorage_importable", lambda: secretstorage)
        # The runner has a live D-Bus session with a reachable Secret
        # Service; left unstubbed, these probe the real bus and the doctor
        # takes the "reachable" branch instead of the one under test (which
        # passed wherever there was no bus, and failed only on CI).
        monkeypatch.setattr(setup_mod, "_secret_service_reachable", lambda: False)
        monkeypatch.setattr(setup_mod, "_secret_service_present", lambda: False)
        monkeypatch.setattr(setup_mod, "KEYRING_AVAILABLE", True)
        monkeypatch.setattr(setup_mod, "_keyring_usable", lambda: False)
        monkeypatch.setattr(setup_mod, "_keyring_backend", lambda: None)
        monkeypatch.setattr(setup_mod, "_KEYCHAIN_DIAGNOSED", False)
        monkeypatch.setattr(setup_mod, "_KEYCHAIN_DIAGNOSIS", "")

    def test_install_line_uses_pip_inside_a_venv(self, monkeypatch):
        monkeypatch.setattr(setup_mod, "_interpreter_is_venv", lambda: True)
        monkeypatch.setattr(setup_mod, "_gnome_keyring_daemon_present", lambda: True)
        assert setup_mod._keychain_install_command() == "pip install secretstorage keyring"

    def test_install_line_uses_apt_on_the_system_python(self, monkeypatch):
        monkeypatch.setattr(setup_mod, "_interpreter_is_venv", lambda: False)
        assert "apt install" in setup_mod._keychain_install_command()
        assert "pip install" not in setup_mod._keychain_install_command()

    def test_diagnosis_names_the_missing_binding_in_a_venv(self, monkeypatch):
        self._venv(monkeypatch)
        diagnosis = setup_mod._keychain_diagnosis()
        assert "secretstorage" in diagnosis
        assert "virtualenv" in diagnosis

    def test_diagnosis_does_not_blame_a_missing_binding_when_it_is_there(self, monkeypatch):
        self._venv(monkeypatch, secretstorage=True)
        assert "secretstorage' is not" not in setup_mod._keychain_diagnosis()

    def test_the_hint_never_tells_a_venv_to_use_apt_for_python_packages(self, monkeypatch):
        self._venv(monkeypatch)
        monkeypatch.setattr(setup_mod, "_gnome_keyring_daemon_present", lambda: True)
        hint = setup_mod._keychain_setup_hint()
        assert "pip install secretstorage keyring" in hint
        assert "apt install gnome-keyring" not in hint
        assert "python3-keyring" not in hint

    def test_the_hint_tells_the_system_python_to_use_apt(self, monkeypatch):
        self._venv(monkeypatch)
        monkeypatch.setattr(setup_mod, "_interpreter_is_venv", lambda: False)
        hint = setup_mod._keychain_setup_hint()
        assert "apt install gnome-keyring" in hint
        assert "pip install secretstorage" not in hint

    def test_doctor_reports_the_interpreter_and_where_keyring_came_from(
        self, monkeypatch, tmp_path, capsys
    ):
        self._venv(monkeypatch)
        monkeypatch.setattr(setup_mod, "_SECRETS_PATH", tmp_path / "secrets.yaml")
        monkeypatch.setattr(setup_mod, "_keyring_installed_where", lambda: "/v/site-packages (pip)")
        monkeypatch.delenv("ONIT_ALLOW_FILE_SECRETS", raising=False)
        setup_mod.run_doctor()
        out = capsys.readouterr().out
        assert "interpreter       virtualenv" in out
        assert "keyring from      /v/site-packages (pip)" in out
        assert "pip install secretstorage keyring" in out

    def test_doctor_warns_when_the_daemon_binary_is_absent(self, monkeypatch, tmp_path, capsys):
        self._venv(monkeypatch)
        monkeypatch.setattr(setup_mod, "_SECRETS_PATH", tmp_path / "secrets.yaml")
        monkeypatch.setattr(setup_mod, "_gnome_keyring_daemon_present", lambda: False)
        monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1001/bus")
        monkeypatch.delenv("ONIT_ALLOW_FILE_SECRETS", raising=False)
        setup_mod.run_doctor()
        assert "gnome-keyring-daemon binary is not on PATH" in capsys.readouterr().out


class TestVenvIsNeverExternallyManaged:
    """A venv must never be told "use apt", and never told "backend none".

    The box that produced this: ``uv pip install secretstorage keyring``
    succeeded in ``/home/rowel/.venv``, and ``--doctor`` still printed
    ``keyring backend none`` and ``pip usable NO (externally managed -- use
    apt)``. Both lines were wrong. ``sysconfig.get_path("stdlib")`` from
    inside a venv points at the *base* install, whose EXTERNALLY-MANAGED
    marker has nothing to do with the venv; and ``get_keyring()`` returning
    None only means discovery ran before the binding was there.
    """

    def test_pip_is_usable_inside_a_venv(self, monkeypatch):
        monkeypatch.setattr(setup_mod, "_interpreter_is_venv", lambda: True)
        monkeypatch.setattr(sys, "platform", "linux")
        assert setup_mod._pip_install_usable().startswith("yes")

    def test_the_system_python_still_reports_externally_managed(self, monkeypatch, tmp_path):
        monkeypatch.setattr(setup_mod, "_interpreter_is_venv", lambda: False)
        monkeypatch.setattr(sys, "platform", "linux")
        (tmp_path / "EXTERNALLY-MANAGED").write_text("")
        monkeypatch.setattr(sysconfig, "get_path", lambda name: str(tmp_path))
        assert "externally managed" in setup_mod._pip_install_usable()

    def test_a_none_backend_is_rediscovered(self, monkeypatch):
        """get_keyring() -> None is not the answer; discovery is re-run."""
        sentinel = object()
        monkeypatch.setattr(setup_mod, "KEYRING_AVAILABLE", True)
        monkeypatch.setattr(setup_mod.keyring, "get_keyring", lambda: None)
        monkeypatch.setattr(setup_mod, "_keyring_backend_rediscovered", lambda: sentinel)
        assert setup_mod._keyring_backend() is sentinel

    def test_rediscovery_falls_back_to_secret_service(self, monkeypatch):
        """When init_backend finds nothing, the Secret Service backend is tried."""
        import types

        class FakeKeyring:
            priority = 1

        fake = types.ModuleType("keyring.backends.SecretService")
        fake.Keyring = FakeKeyring
        monkeypatch.setitem(sys.modules, "keyring.backends.SecretService", fake)
        monkeypatch.delitem(sys.modules, "keyring.backends", raising=False)
        # init_backend is patched to find nothing, so the fallback is what runs.
        import keyring.core as keyring_core

        monkeypatch.setattr(keyring_core, "init_backend", lambda: None)
        backend = setup_mod._keyring_backend_rediscovered()
        assert isinstance(backend, FakeKeyring)

    def test_rediscovery_returns_none_when_the_backend_is_unusable(self, monkeypatch):
        """A backend that raises on use is reported as no backend at all."""
        import types

        class BrokenKeyring:
            @property
            def priority(self):
                raise RuntimeError("no dbus")

        fake = types.ModuleType("keyring.backends.SecretService")
        fake.Keyring = BrokenKeyring
        monkeypatch.setitem(sys.modules, "keyring.backends.SecretService", fake)
        monkeypatch.delitem(sys.modules, "keyring.backends", raising=False)
        import keyring.core as keyring_core

        monkeypatch.setattr(keyring_core, "init_backend", lambda: None)
        assert setup_mod._keyring_backend_rediscovered() is None

    def test_diagnosis_blames_the_daemon_when_python_is_complete(self, monkeypatch):
        monkeypatch.setattr(setup_mod, "_interpreter_is_venv", lambda: True)
        monkeypatch.setattr(setup_mod, "_secretstorage_importable", lambda: True)
        monkeypatch.setattr(setup_mod, "KEYRING_AVAILABLE", True)
        monkeypatch.setattr(setup_mod, "_keyring_backend", lambda: None)
        monkeypatch.setattr(setup_mod, "_KEYCHAIN_DIAGNOSED", False)
        monkeypatch.setattr(setup_mod, "_KEYCHAIN_DIAGNOSIS", "")
        monkeypatch.setattr(sys, "platform", "linux")
        diagnosis = setup_mod._keychain_diagnosis()
        assert "Secret Service" in diagnosis
        assert "secretstorage' is not" not in diagnosis

    def test_the_install_line_names_apt_for_the_daemon_only(self, monkeypatch):
        monkeypatch.setattr(setup_mod, "_interpreter_is_venv", lambda: True)
        monkeypatch.setattr(setup_mod, "_gnome_keyring_daemon_present", lambda: False)
        line = setup_mod._keychain_install_command()
        assert "apt install gnome-keyring" in line
        assert "pip install secretstorage keyring" in line

    def test_doctor_does_not_send_a_venv_to_apt_for_python_packages(
        self, monkeypatch, tmp_path, capsys
    ):
        monkeypatch.setattr(setup_mod, "_interpreter_is_venv", lambda: True)
        monkeypatch.setattr(setup_mod, "_secretstorage_importable", lambda: True)
        monkeypatch.setattr(setup_mod, "_gnome_keyring_daemon_present", lambda: False)
        monkeypatch.setattr(setup_mod, "_keyring_usable", lambda: False)
        monkeypatch.setattr(setup_mod, "_keyring_backend", lambda: None)
        monkeypatch.setattr(setup_mod, "_KEYCHAIN_DIAGNOSED", False)
        monkeypatch.setattr(setup_mod, "_KEYCHAIN_DIAGNOSIS", "")
        monkeypatch.setattr(setup_mod, "_SECRETS_PATH", tmp_path / "secrets.yaml")
        monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1001/bus")
        monkeypatch.delenv("ONIT_ALLOW_FILE_SECRETS", raising=False)
        setup_mod.run_doctor()
        out = capsys.readouterr().out
        assert "python3-secretstorage" not in out
        assert "apt install gnome-keyring" in out
