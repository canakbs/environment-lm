"""Print the runtime's PyTorch/CUDA device information."""

from __future__ import annotations

import json


def main() -> None:
    import torch

    report = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count(),
        "gpus": [],
    }
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            report["gpus"].append(
                {
                    "index": index,
                    "name": properties.name,
                    "total_vram_gib": round(properties.total_memory / (1024**3), 2),
                }
            )
    try:
        import transformers

        report["transformers_version"] = transformers.__version__
    except ImportError:
        report["transformers_version"] = "not installed"
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
