from itertools import count

import verifiers.v1 as vf


class RaidTask(vf.Task[vf.TaskData]):
    pass


class FrozenRaidTask(RaidTask):
    @vf.intercept
    def observed_model(self, response: vf.Response, trace: vf.Trace) -> None:
        # The native eval client reads this name from the provider reply.
        observed = trace.info.setdefault("uldir_response_models", {})
        observed[response.model] = observed.get(response.model, 0) + 1


class RaidTaskset(vf.Taskset[RaidTask, vf.TasksetConfig]):
    INFINITE = True

    def load(self):
        for _ in count():
            yield RaidTask(vf.TaskData(name="mythic-uldir"))
