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
    if any(trace.info.get("uldir", {}).get("receipt", {}).get("donor_hash")
           for episode in episodes for trace in episode.traces):
        raise ValueError("frozen donor recipients are evaluation only")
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
        traces.append((trace, guild, generation))

    if len(chains) != len(episodes) or len(chains) < 2:
        # An infrastructure failure makes the cohort incomplete. Unassigned nodes
        # produce no optimizer sample in the upstream train sink.
        return
    first = next(iter(chains.values()))[0]
    guilds = set(first["guild_rewards"])
    for receipt, _ in chains.values():
        if set(receipt["guild_rewards"]) != guilds or receipt["condition"] != first["condition"]:
            raise ValueError("RLOO requires independent chains from the same task condition")

    # The guild arm compares corresponding guilds across replicas. The other two
    # arms receive one shared race return no matter how many guilds or roots ran.
    keys = sorted(guilds) if credit == "guild" else [None]
    by_key = {}
    for key in keys:
        chain_returns = [
            generation_returns(receipt["guild_rewards"][key] if key is not None
                               else receipt["race_rewards"], credit)
            for receipt, _ in chains.values()
        ]
        by_key[key] = leave_one_out(chain_returns)
    for index, (_, traces) in enumerate(chains.values()):
        for trace, guild, generation in traces:
            key = guild if credit == "guild" else None
            assign_advantages(trace, by_key[key][index][generation - 1])
