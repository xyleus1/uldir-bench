from itertools import count

import verifiers.v1 as vf


class RaidTask(vf.Task[vf.TaskData]):
    pass


class RaidTaskset(vf.Taskset[RaidTask, vf.TasksetConfig]):
    INFINITE = True

    def load(self):
        for _ in count():
            yield RaidTask(vf.TaskData(name="mythic-uldir"))
