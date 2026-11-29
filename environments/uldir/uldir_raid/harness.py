"""Keep a player's long-lived Prime Agent session inside the trainer's model window."""

from uldir_relay.harness import UldirPrimeAgentHarness
from uldir.policy import CONTEXT_TOKENS


class RaidHarness(UldirPrimeAgentHarness):
    model_limits = {"contextWindow": CONTEXT_TOKENS, "maxTokens": 512}
    compaction = {"enabled": True, "reserveTokens": 1024, "keepRecentTokens": 2048}


def samples_fit_context(trace, applied):
    """Prime keeps the first seq_len tokens per branch. Reject a silently clipped action."""
    decisions = {id(trace.nodes[i]) for i in applied}
    for branch in trace.branches:
        if not branch.trainable:
            continue
        offset = 0
        for node in branch.nodes:
            end = offset + len(node.token_ids)
            if end > CONTEXT_TOKENS and id(node) in decisions:
                if node.mask[max(CONTEXT_TOKENS - offset, 0):].any():
                    return False
            offset = end
    return True
