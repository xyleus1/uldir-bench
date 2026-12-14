"""Check a CUDA collective across GPU hosts before loading the checkpoint."""

from datetime import timedelta


def main():
    import torch
    from torch import distributed

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    distributed.init_process_group("nccl", timeout=timedelta(seconds=90), device_id=device)
    try:
        rank, size = distributed.get_rank(), distributed.get_world_size()
        payload = torch.full((4 * 1024**2,), rank + 1, device=device, dtype=torch.float32)
        distributed.all_reduce(payload)
        if not torch.all(payload == size * (size + 1) // 2).item():
            raise RuntimeError("incorrect GPU collective result")
        print(f"Uldir NCCL collective passed on rank {rank}/{size}", flush=True)
    finally:
        distributed.destroy_process_group()


if __name__ == "__main__":
    main()
