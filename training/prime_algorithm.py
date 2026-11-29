"""The only Uldir-specific prime-rl training hook."""

from prime_rl.orchestrator.algo.base import Algorithm, iter_trainable_traces
from prime_rl.orchestrator.algo.routing import assign_advantages, trainable_nodes

from .credit import score_chains


class UldirAlgorithm(Algorithm):
    def __init__(self, config, clients):
        super().__init__(config, clients)
        self.credit = config.credit

    async def score_group(self, episodes):
        score_chains(episodes, self.credit, iter_trainable_traces, assign_advantages, trainable_nodes)
