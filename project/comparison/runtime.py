"""Record hardware and library versions used for neural inference."""

import platform
import subprocess

import torch
import transformers


def runtime_info(device, batch_size):
    hardware = platform.processor() or platform.machine()
    if device == "cuda":
        hardware = torch.cuda.get_device_name()
    elif platform.system() == "Darwin":
        chip = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=False,
        )
        hardware = chip.stdout.strip() or hardware
    return dict(
        device=device,
        hardware=hardware,
        system=platform.platform(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        cuda=torch.version.cuda,
        batch_size=batch_size,
    )
