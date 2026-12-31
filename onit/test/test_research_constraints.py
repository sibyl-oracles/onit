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
"""M7/M8: the hard-constraint check covers utmos/wer and percent caps."""

from onit.research.campaign import CampaignController
from onit.research.spec import CampaignSpec


def _controller(constraints: dict[str, str]) -> CampaignController:
    spec = CampaignSpec.from_dict(
        {
            "id": "c",
            "task": "null",
            "target": {"metric": "utmos", "goal": ">= 4.3"},
            "constraints": constraints,
        }
    )
    c = CampaignController.__new__(CampaignController)
    c.spec = spec
    return c


class TestConstraintCheck:
    def test_all_four_metrics_pass(self):
        c = _controller({"params": "< 1M", "rtf": "< 1.0", "utmos": ">= 4.3", "wer": "< 3%"})
        assert (
            c._constraint_violations({"params_m": 0.9, "rtf": 0.8, "utmos": 4.4, "wer": 0.02}) == []
        )

    def test_percent_cap_is_fraction_scale(self):
        c = _controller({"wer": "< 3%"})
        v = c._constraint_violations({"wer": 0.05})
        assert len(v) == 1 and "wer" in v[0]
        assert c._constraint_violations({"wer": 0.02}) == []

    def test_utmos_floor(self):
        c = _controller({"utmos": ">= 4.3"})
        assert len(c._constraint_violations({"utmos": 4.2})) == 1
        assert c._constraint_violations({"utmos": 4.3}) == []

    def test_params_cap(self):
        c = _controller({"params": "< 1M"})
        assert len(c._constraint_violations({"params_m": 1.2})) == 1
        assert c._constraint_violations({"params_m": 0.99}) == []

    def test_unmeasured_metric_is_not_a_violation(self):
        # a constraint on a metric the bench did not produce is skipped,
        # not failed -- the null task has no utmos to measure.
        c = _controller({"utmos": ">= 4.3"})
        assert c._constraint_violations({"params_m": 0.5}) == []
