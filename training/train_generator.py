"""Continue training the SS flow of TRELLIS-OA with the trainer of the official TRELLIS repository.

Set TRELLIS_ROOT to a checkout of https://github.com/microsoft/TRELLIS with its training dependencies.
The settings of the paper are in training/configs/ss_flow.json.

  TRELLIS_ROOT=... python -m training.train_generator train --init path/to/trellis_oa/ckpts/ss_flow \
      --data data/ss_index.jsonl --output_dir runs/ss_flow --num_gpus 8
  python -m training.train_generator export \
      --checkpoint runs/ss_flow/ckpts/denoiser_ema0.9999_step0035000.pt --out checkpoints/ss_flow
"""
import argparse
import json
import os
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

CONFIG = Path(__file__).parent / "configs" / "ss_flow.json"


def patch_trellis():
    import trellis.datasets
    from trellis.trainers.base import Trainer
    from trellis.trainers.basic import BasicTrainer

    from training.generator_dataset import NpzImageConditionedSSLatent
    trellis.datasets.NpzImageConditionedSSLatent = NpzImageConditionedSSLatent

    # start the EMA from the fine-tuned weights
    finetune_from = BasicTrainer.finetune_from

    def finetune_from_with_ema(self, checkpoint):
        finetune_from(self, checkpoint)
        if hasattr(self, "ema_params"):
            with torch.no_grad():
                for ema in self.ema_params:
                    for e, p in zip(ema, self.master_params):
                        e.copy_(p)

    BasicTrainer.finetune_from = finetune_from_with_ema
    Trainer.snapshot = Trainer.snapshot_dataset = lambda self, *args, **kwargs: None

    default = json.JSONEncoder.default
    json.JSONEncoder.default = lambda self, o: o.tolist() if isinstance(o, (np.generic, np.ndarray)) else default(self, o)


def train(args):
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    init = output / "init_denoiser.pt"
    if not init.exists():
        torch.save(load_file(f"{args.init}.safetensors"), init)
    config = json.loads(CONFIG.read_text())
    config["trainer"]["args"]["finetune_ckpt"] = {"denoiser": str(init.resolve())}
    (output / "config.json").write_text(json.dumps(config, indent=4))

    sys.argv = ["train.py", "--config", str(output / "config.json"), "--output_dir", str(output),
                "--data_dir", args.data, "--num_gpus", str(args.num_gpus), "--auto_retry", "0"]
    import train as trellis_train
    source = (Path(os.environ["TRELLIS_ROOT"]) / "train.py").read_text()
    main_block = textwrap.dedent(source.split("if __name__ == '__main__':", 1)[1])
    exec(compile(main_block, "train.py", "exec"), trellis_train.__dict__)


def export(args):
    import canis  # noqa: F401  (sets ATTN_BACKEND=xformers before importing trellis)
    from third_party.trellis import models
    config = json.loads(CONFIG.read_text())["models"]["denoiser"]
    model = getattr(models, config["name"])(**config["args"])   # fp16 blocks, as CANIS loads them
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, f"{args.out}.safetensors")
    Path(f"{args.out}.json").write_text(json.dumps(config, indent=4))


# The training processes import this module again, so the patches are applied at import.
if os.environ.get("TRELLIS_ROOT"):
    sys.path.insert(0, os.environ["TRELLIS_ROOT"])
    patch_trellis()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train")
    p.add_argument("--init", required=True, help="SS flow of TRELLIS-OA, without .safetensors")
    p.add_argument("--data", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--num_gpus", type=int, default=8)
    p = sub.add_parser("export")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "export":
        export(args)
    elif not os.environ.get("TRELLIS_ROOT"):
        sys.exit("Set TRELLIS_ROOT to a checkout of https://github.com/microsoft/TRELLIS")
    else:
        train(args)
