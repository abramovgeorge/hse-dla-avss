import io
import math
import platform
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.benchmark import Timer
from torch.utils.flop_counter import FlopCounterMode

MIB = 1024**2


def additional_metrics(model, inference_step, audio_seconds, checkpoint_path=None, warmup=20, iterations=100):
    device = next(model.parameters()).device
    gpu = device.type == "cuda"
    cuda_device = torch.cuda.device(device if gpu else None)

    with cuda_device, torch.inference_mode():
        for _ in range(warmup):
            inference_step()

        peak_mib = None
        if gpu:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            inference_step()
            torch.cuda.synchronize(device)
            peak_mib = torch.cuda.max_memory_allocated(device) / MIB

        timer = Timer(
            "inference_step()",
            globals={"inference_step": inference_step}
        )
        timing = timer.timeit(number=iterations)

    with torch.inference_mode(False), torch.no_grad(), FlopCounterMode(display=False) as counter:
        inference_step()
    flops = counter.get_total_flops()

    with io.BytesIO() as buffer:
        torch.save(model.state_dict(), buffer)
        weights_mib = buffer.tell() / MIB

    return {
        "gpu": torch.cuda.get_device_name(device) if gpu else None,
        "audio_seconds": audio_seconds,
        "gflops": flops / 1e9,
        "peak_gpu_memory_mib": peak_mib,
        "mean_inference_ms": timing.mean * 1000,
        "real_time_factor": timing.mean / audio_seconds,
        "parameters": sum(param.numel() for param in model.parameters()),
        "checkpoint_mib": (
            Path(checkpoint_path).stat().st_size / MIB if checkpoint_path else None
        ),
        "weights_mib": weights_mib,
    }
