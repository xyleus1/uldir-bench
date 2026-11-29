---
name: uldir-player
description: Inspect one World of Warcraft character's events and use its connected player SDK.
---

Start in the Uldir Bench checkout. Use the character name and RPC endpoint supplied for this session.

```python
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()))
from wow import Player

player = Player(character, endpoint)
recent = player.events(limit=12)
```

Keep the player object and event cursor in the kernel between turns. To wait for raid chat after the last event you handled, call `player.wait(since=cursor, types=("chat",), seconds=5)`. Retain the returned sequence number for the next call.

Use `player.lua(source)` for actions. The BfA adapter evaluates Lua in the seat's bounded interpreter and issues ordinary input to its private game window. Inspect the result and any script errors before issuing a follow-up. If a connection drops after submitting an action, check the event stream before repeating it.
