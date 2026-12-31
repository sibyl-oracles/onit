# Copyright 2025 Rowel Atienza. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""M8: brief parser -- prose research statement -> campaign spec dict."""

import pytest

from onit.research.brief import parse_brief
from onit.research.spec import CampaignSpec, SpecError

BRIEF = (
    "train a TTS model with UTMOSv2 >= 4.3, params < 1M, RTF < 1.0, WER less than 3%, use LJSpeech"
)


class TestParseBrief:
    def test_the_tts_brief_parses_fully(self):
        d = parse_brief(BRIEF)
        assert d["task"] == "tts-ljspeech"
        assert d["target"]["metric"] == "utmos"
        assert d["target"]["goal"] == ">= 4.3"
        assert d["constraints"]["params"] == "< 1M"
        assert d["constraints"]["rtf"] == "< 1"
        assert d["constraints"]["wer"] == "< 3%"
        assert d["constraints"]["utmos"] == ">= 4.3"

    def test_brief_roundtrips_through_the_spec_validator(self):
        spec = CampaignSpec.from_dict(parse_brief(BRIEF))
        assert spec.task == "tts-ljspeech"
        assert spec.metric == "utmos"
        assert spec.goal.met(4.4) and not spec.goal.met(4.2)

    def test_prose_ops_map_to_symbols(self):
        d = parse_brief("WER less than 5% and params under 2M")
        assert d["constraints"]["wer"] == "< 5%"
        assert d["constraints"]["params"] == "< 2M"

    def test_no_parsable_metric_is_a_named_error(self):
        with pytest.raises(SpecError) as e:
            parse_brief("do something great")
        assert "no parsable" in str(e.value)

    def test_id_is_a_safe_slug(self):
        d = parse_brief(BRIEF)
        assert d["id"] == "train-a-tts-model"

    def test_explicit_id_wins(self):
        d = parse_brief(BRIEF, campaign_id="efficientspeech-2")
        assert d["id"] == "efficientspeech-2"

    def test_no_tts_mention_falls_back_to_null(self):
        d = parse_brief("make a model with MOS >= 4.3, params < 10M")
        assert d["task"] == "null"
        assert d["constraints"]["params"] == "< 10M"

    def test_budget_defaults_are_loop_sized(self):
        d = parse_brief(BRIEF)
        assert d["budget"]["max_iterations"] == 200
        assert d["budget"]["wall_clock"] == "24h"
