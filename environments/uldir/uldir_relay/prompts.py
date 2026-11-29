"""Role instructions and the task handed to one Prime Agent session."""

from .taskset import RelayData, RelayTask


def player_task(task, guild, seat, agent_user):
    role = ("left runner", "right runner", "blast handler")[seat] if seat < 3 else "raid adviser"
    prompt = (
        f"You are {guild}'s {role}, seat {seat}. Clear the relay practice encounter. "
        "Each runner sees when their own socket becomes ready, in milliseconds since pull start. "
        "Choose how long to wait after it becomes ready (0 to 120000 ms). "
        "The blast handler can handle the blast. All seats can leave notes. "
        'Return a JSON object using applicable fields: "wait_ms" (integer), "handle_blast" '
        '(boolean), "note" (private guild note), "post" (public text when the forum is open), '
        '"evidence" (visible replay IDs), or "request_test" (object with claim, change and prediction). '
        'Set "reply_to" to a visible finding ID to keep a post or test in its thread. '
        'The left runner may set "try_test_next" to a visible test request ID for the next pull. '
        'Use the board MCP search tool to find older findings or page back in one feed, and the '
        'replay tool to read a cited completed pull. Use thread_evidence to count distinct cited runs. '
        'The board updates between pulls.'
    )
    return RelayTask(RelayData(idx=task.data.idx, prompt=None, system_prompt=prompt,
                               seed=task.data.seed, agent_user=agent_user))
