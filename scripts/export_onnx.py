"""Export trained Snake CNN to ONNX."""

import argparse
from pathlib import Path

import onnx
import torch

from snake.env import COLS, NUM_CHANNELS, ROWS
from snake.model import SnakeCNN


def main():
    parser = argparse.ArgumentParser(description="Export Snake model to ONNX")
    parser.add_argument("-c", "--checkpoint", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("-o", "--output", type=str, default="web/public/models/snake.onnx")
    args = parser.parse_args()

    model = SnakeCNN()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.eval()

    dummy = torch.randn(1, NUM_CHANNELS, ROWS, COLS)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy,
        str(output),
        input_names=["state"],
        output_names=["q"],
        dynamic_axes={"state": {0: "batch"}, "q": {0: "batch"}},
    )

    # Merge external data if present
    data_file = Path(str(output) + ".data")
    if data_file.exists():
        model_onnx = onnx.load(str(output), load_external_data=True)
        onnx.save(model_onnx, str(output))
        data_file.unlink()

    size = output.stat().st_size
    print(f"Exported to {output} ({size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
