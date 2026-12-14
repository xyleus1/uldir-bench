"""Sample the rollout host during a race. Each row uses readings from the same host."""
import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import shutil
import subprocess
import time


def host_sample():
    sample = {"unix_seconds": time.time()}
    try:
        cpu = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
        sample.update(cpu_ticks=sum(cpu), cpu_idle_ticks=cpu[3] + cpu[4])
        mem = {k: int(v.split()[0]) for k, v in (row.split(":") for row in Path("/proc/meminfo").read_text().splitlines())}
        sample.update(ram_total_mib=mem["MemTotal"] // 1024, ram_used_mib=(mem["MemTotal"] - mem["MemAvailable"]) // 1024)
    except (OSError, IndexError, KeyError, ValueError):
        pass
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            result = subprocess.run([smi, "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                                    capture_output=True, text=True, check=True, timeout=3)
            sample["gpus"] = [dict(zip(("device", "used_mib", "busy_pct"), map(int, line.split(",")), strict=True))
                              for line in result.stdout.splitlines()]
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return sample


@asynccontextmanager
async def record_capacity(path, disk_paths=()):
    stopped = asyncio.Event()

    async def record():
        with path.open("x", encoding="utf-8", buffering=1) as stream:
            previous = None
            while True:
                row = await asyncio.to_thread(host_sample)
                if disk_paths:
                    row["disks"] = {str(path): shutil.disk_usage(path)._asdict() for path in disk_paths}
                if "cpu_ticks" in row and previous and row["cpu_ticks"] > previous["cpu_ticks"]:
                    ticks = row["cpu_ticks"] - previous["cpu_ticks"]
                    row["cpu_busy_pct"] = round(100 * (1 - (row["cpu_idle_ticks"] - previous["cpu_idle_ticks"]) / ticks), 2)
                previous = row if "cpu_ticks" in row else None
                stream.write(json.dumps(row) + "\n")
                try:
                    await asyncio.wait_for(stopped.wait(), 10)
                    return
                except TimeoutError:
                    continue
    task = asyncio.create_task(record())
    try:
        yield
    finally:
        stopped.set()
        await task
