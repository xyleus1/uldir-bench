"""Checkpoint shared by Uldir evaluation, rollout workers and the optimizer."""

import re

MODEL = "Qwen/Qwen3.8-2.4T-A95B"
REVISION = "4f885e51d6bbfee5866446d56d3f96f336c39723"
PRECISION = "bfloat16"
CONTEXT_TOKENS = 16_384
# Pinned BF16 weight index size before runtime memory.
WEIGHT_BYTES = 4_892_365_451_008
ADAPTER_VERSION = re.compile(r"sha256:[0-9a-f]{64}")
ADAPTER_ALIAS = re.compile(r"uldir-[0-9a-f]{64}")


def adapter_alias(version):
    return "uldir-" + version.removeprefix("sha256:")
