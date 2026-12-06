"""Credit assignment for the Uldir training recipes."""

from math import isfinite

from prime_rl.orchestrator.algo.base import Algorithm, iter_trainable_traces
from prime_rl.orchestrator.algo.routing import assign_advantages, trainable_nodes
from prime_rl.orchestrator.utils import train_work
from prime_rl.utils.logger import get_logger

from uldir.policy import ADAPTER_VERSION
from uldir.race import RACE_REWARD, SEATS

from .credit import score_chains


class UldirAlgorithm(Algorithm):
    def __init__(self, config, clients):
        super().__init__(config, clients)
        self.credit = config.credit

    async def score_group(self, episodes):
        score_chains(episodes, self.credit, iter_trainable_traces, assign_advantages, trainable_nodes)


def _race_result(episode, traces):
    try:
        work = train_work(episode)
    except ValueError:
        return None
    if work.policy is None or work.policy.start != work.step - 1:
        return None

    seats = set()
    results = set()
    for trace in traces:
        info = trace.info.get("uldir_race")
        reward = trace.rewards.get(RACE_REWARD)
        if (not isinstance(info, dict) or info.get("status") != "cleared"
                or reward is None or not trainable_nodes(trace)):
            return None

        race_id = info.get("race_id")
        adapter = info.get("adapter_version")
        checkpoint = info.get("checkpoint_step")
        seat = info.get("seat")
        guild = info.get("guild")
        if (not isinstance(race_id, str) or not race_id
                or not isinstance(adapter, str) or not ADAPTER_VERSION.fullmatch(adapter)
                or type(checkpoint) is not int or checkpoint != work.policy.start
                or not isinstance(guild, str) or not guild
                or type(seat) is not int or not 0 <= seat < SEATS
                or not isfinite(reward.value)):
            return None
        seats.add((guild, seat))
        results.add((race_id, (checkpoint, adapter), reward.value))

    if len(seats) == len(traces) and len(results) == 1:
        return results.pop()
    return None


class RaceGRPOAlgorithm(Algorithm):
    def __init__(self, config, clients):
        super().__init__(config, clients)
        self.seats_per_race = config.seats_per_race

    async def score_group(self, episodes):
        trainable = list(iter_trainable_traces(episodes))
        if not trainable:
            return

        rosters = [[trace for source, trace in trainable if source is episode] for episode in episodes]
        advantage = 0.0
        error = "expected two distinct complete rosters"
        if (len(episodes) == 2 and episodes[0].id != episodes[1].id
                and all(len(roster) == self.seats_per_race for roster in rosters)
                and len({trace.id for _, trace in trainable}) == 2 * self.seats_per_race):
            left, right = (_race_result(episode, roster) for episode, roster in zip(episodes, rosters))
            error = "expected verified clears from one policy checkpoint"
            if left is not None and right is not None:
                left_id, left_policy, left_reward = left
                right_id, right_policy, right_reward = right
                if left_id != right_id and left_policy == right_policy:
                    advantage = (left_reward - right_reward) / 2
                    error = "tied return"

        if not advantage:
            for _, trace in trainable:
                assign_advantages(trace, 0.0)
            get_logger().info("Discarding Uldir race comparison: {}", error)
            return

        for roster, value in zip(rosters, (advantage, -advantage)):
            for trace in roster:
                assign_advantages(trace, value)
