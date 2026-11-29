"""Enumerate relay practice seeds and bind each raider to its board scope."""

from itertools import count

from pydantic import Field
import verifiers.v1 as vf

from .team_server import BoardScope, BoardTools


class RelayData(vf.TaskData):
    seed: int = 0
    replicate: int = 0
    paired_eval: bool = False


class RelayTask(vf.Task[RelayData, BoardScope]):
    board_scope: BoardScope | None = None

    async def setup(self, trace, runtime):
        if self.board_scope is not None:
            trace.state.directory = self.board_scope.directory
            trace.state.guild = self.board_scope.guild
            trace.state.generation = self.board_scope.generation


class RelayTasksetConfig(vf.TasksetConfig):
    # One native evaluation rollout per explicitly enumerated seed/replicate.
    # Training uses multiple independent stochastic rollouts per task instead.
    paired_eval: bool = False
    replicates_per_seed: int = Field(1, ge=1)


class RelayTaskset(vf.Taskset[RelayTask, RelayTasksetConfig]):
    INFINITE = True

    @classmethod
    def toolsets(cls, config):
        return [BoardTools(vf.SharedToolsetConfig())]

    def load(self):
        for i in count():
            seed, replicate = divmod(i, self.config.replicates_per_seed)
            yield RelayTask(RelayData(name=f"relay-practice-{i}", prompt=None, seed=seed,
                                      replicate=replicate, paired_eval=self.config.paired_eval))
