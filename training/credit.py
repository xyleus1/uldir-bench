"""Assign actor credit once per sampled node, using independent races as replicates."""

from math import isfinite

from .rewards import generation_returns, leave_one_out


def check_sampled_node(node, dispatch_version=None):
    """Validate at source. Verifiers can pad short logprob streams during compilation."""
    count = sum(bool(bit) for bit in node.mask)
    if not count:
        return
    if len(node.mask) != len(node.token_ids):
        raise ValueError("token IDs and sampled mask differ in length")
    if node.logprobs is None or len(node.logprobs) != count:
        raise ValueError("each sampled token needs its original behavior logprob")
    if any(not isfinite(float(v)) or v > 0 for v in node.logprobs):
        raise ValueError("invalid behavior logprob")
    end = 0
    for span in node.weight_versions or ():
        known = str(span.version).isdecimal() or (span.version == "default" and dispatch_version == 0)
        if span.start != end or span.end <= end or not known:
            raise ValueError("invalid sampled weight version spans")
        end = span.end
    if end != count:
        raise ValueError("sampled token missing its engine weight version")


def score_chains(episodes, credit, trainable_traces, assign_advantages, trainable_nodes):
    """Called by the tagged prime-rl Algorithm.score_group hook."""
    for episode in episodes:
        for trace in episode.traces:
            receipt = trace.info.get("uldir", {}).get("receipt", {})
            if receipt.get("donor_hash"):
                raise ValueError("frozen donor recipients are evaluation only")
            if receipt.get("paired_eval"):
                raise ValueError("training baselines require independent sampling seeds")
    if len({episode.id for episode in episodes}) != len(episodes):
        raise ValueError("a rollout history cannot occur twice in its own baseline group")
    chains = {}
    for episode, trace in trainable_traces(episodes):
        data = trace.info["uldir"]
        receipt = data["receipt"]
        guild, generation = data["guild"], data["generation"]
        if generation not in (1, 2) or guild not in receipt["guild_rewards"]:
            raise ValueError("trace does not belong to a scored guild and generation")
        if episode.id not in chains:
            chains[episode.id] = (receipt, [])
        expected, traces = chains[episode.id]
        if receipt != expected:
            raise ValueError("inconsistent server receipts inside one chain")
        work = getattr(getattr(episode, "run", None), "work", None)
        dispatch_version = getattr(getattr(work, "policy", None), "start", None)
        for node in trainable_nodes(trace):
            check_sampled_node(node, dispatch_version)
        traces.append((trace, guild, generation, data["seat"]))

    if len(chains) != len(episodes) or len(chains) < 2:
        # An infrastructure failure makes the cohort incomplete. Unassigned nodes
        # produce no optimizer sample in the upstream train sink.
        return
    first = next(iter(chains.values()))[0]
    guilds = set(first["guild_rewards"])
    for receipt, traces in chains.values():
        if (set(receipt["guild_rewards"]) != guilds or receipt["condition"] != first["condition"]
                or receipt["seats"] != first["seats"]):
            raise ValueError("RLOO requires independent chains from the same task condition")
        expected_roster = {
            (guild, generation, seat)
            for guild in guilds
            for generation in (1, 2)
            for seat in range(receipt["seats"])
        }
        observed_roster = [(guild, generation, seat) for _, guild, generation, seat in traces]
        if set(observed_roster) != expected_roster or len(observed_roster) != len(expected_roster):
            raise ValueError("missing or duplicate generation/guild/seat in the training roster")

    # The guild arm compares corresponding guilds across replicas. The other two
    # arms receive one shared race return no matter how many guilds or roots ran.
    is_guild_credit = credit == "guild"
    scopes = sorted(guilds) if is_guild_credit else [None]
    advantages_by_scope = {}
    for scope in scopes:
        chain_returns = [
            generation_returns(receipt["guild_rewards"][scope] if scope is not None
                               else receipt["race_rewards"], credit)
            for receipt, _ in chains.values()
        ]
        advantages_by_scope[scope] = leave_one_out(chain_returns)
    for chain_index, (_, traces) in enumerate(chains.values()):
        for trace, guild, generation, _ in traces:
            scope = guild if is_guild_credit else None
            generation_advantages = advantages_by_scope[scope][chain_index]
            assign_advantages(trace, generation_advantages[generation - 1])
