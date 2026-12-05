# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from vllm.v1.engine import ReconfigureDistributedRequest

SUPPORTS_FAULT_SCALE_UP = hasattr(ReconfigureDistributedRequest, "existing_dp_ranks")
