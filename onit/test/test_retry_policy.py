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

"""The retry policy's rules, without a model, a host, or a loop."""

import pytest

from onit.model.serving.retry import (
    BACKOFF_CAP_S,
    MAX_TIMEOUT_RETRIES,
    RetryPolicy,
)


class TestEffortLadder:
    def test_thinking_on_starts_medium(self):
        assert RetryPolicy(True).responses_effort == "medium"

    def test_thinking_off_starts_low(self):
        assert RetryPolicy(False).responses_effort == "low"

    def test_medium_steps_down_to_low(self):
        policy = RetryPolicy(True)
        policy.downgrade_responses_effort()
        assert policy.responses_effort == "low"

    def test_low_steps_down_to_omitted(self):
        policy = RetryPolicy(False)
        policy.downgrade_responses_effort()
        assert policy.responses_effort is None

    def test_omitted_stays_omitted(self):
        policy = RetryPolicy(False)
        policy.downgrade_responses_effort()
        policy.downgrade_responses_effort()
        assert policy.responses_effort is None


class TestReasoningEffortNone:
    def test_effort_400_forces_none(self):
        policy = RetryPolicy(True)
        policy.record_effort_400()
        assert policy.send_reasoning_effort_none(
            is_openai_host=True, has_tools=True, is_reasoning_model=True
        )

    def test_non_reasoning_model_without_tools_gets_none(self):
        policy = RetryPolicy(True)
        assert policy.send_reasoning_effort_none(
            is_openai_host=True, has_tools=False, is_reasoning_model=False
        )

    def test_reasoning_model_with_tools_waits_for_its_own_400(self):
        policy = RetryPolicy(True)
        assert not policy.send_reasoning_effort_none(
            is_openai_host=True, has_tools=True, is_reasoning_model=True
        )

    def test_strip_reasoning_beats_everything(self):
        policy = RetryPolicy(True)
        policy.record_effort_400()
        policy.record_reasoning_rejection()
        assert not policy.send_reasoning_effort_none(
            is_openai_host=True, has_tools=True, is_reasoning_model=True
        )

    def test_non_openai_host_never_sends_none(self):
        policy = RetryPolicy(True)
        policy.record_effort_400()
        assert not policy.send_reasoning_effort_none(
            is_openai_host=False, has_tools=True, is_reasoning_model=True
        )


class TestStickyFlags:
    def test_sampling_rejection_is_sticky(self):
        policy = RetryPolicy(True)
        policy.record_sampling_rejection()
        assert policy.strip_sampling

    def test_reasoning_rejection_is_sticky(self):
        policy = RetryPolicy(True)
        policy.record_reasoning_rejection()
        assert policy.strip_reasoning

    def test_fresh_policy_sends_everything(self):
        policy = RetryPolicy(True)
        assert not policy.strip_sampling
        assert not policy.strip_reasoning
        assert not policy.effort_400


class TestTimeoutBudget:
    def test_one_retry_allowed(self):
        policy = RetryPolicy(True)
        assert policy.timeout_retry_left()
        policy.spend_timeout_retry()
        assert not policy.timeout_retry_left()

    def test_budget_is_one(self):
        assert MAX_TIMEOUT_RETRIES == 1


class TestBackoff:
    def test_exponential_then_capped(self):
        assert RetryPolicy.backoff_seconds(1) == 2
        assert RetryPolicy.backoff_seconds(2) == 4
        assert RetryPolicy.backoff_seconds(3) == 8
        assert RetryPolicy.backoff_seconds(4) == BACKOFF_CAP_S
        assert RetryPolicy.backoff_seconds(5) == BACKOFF_CAP_S

    def test_cap_matches_previous_inline_value(self):
        # The inline expression this replaces was min(2**attempt, 10).
        assert BACKOFF_CAP_S == 10
