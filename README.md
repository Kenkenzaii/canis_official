# CANIS: Generation-Assisted 3D Canonicalization via an Image-Semantic Bridge

[Project page](https://kenkenzaii.github.io/canis_page) | [Checkpoints](https://huggingface.co/Kendong/CANIS)

CANIS rotates a mesh or a point cloud in any pose to its canonical orientation (+Y up, +X front).

## Installation

Linux, an NVIDIA GPU with 24 GB, Python 3.10, PyTorch 2.4.0 and CUDA 11.8.

1. Install [PyTorch 2.4.0](https://pytorch.org/get-started/previous-versions/),
   [PyTorch3D 0.7.9](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md),
   [MinkowskiEngine 0.5.4](https://github.com/NVIDIA/MinkowskiEngine) and
   [Kaolin 0.18.0](https://kaolin.readthedocs.io/en/latest/notes/installation.html).
2. `pip install -r requirements.txt`
3. Download the [checkpoints](https://huggingface.co/Kendong/CANIS) into `checkpoints/` (`hf download Kendong/CANIS --local-dir checkpoints`). DINOv2 is downloaded on the first run.

## Usage

```bash
python run.py path/to/object.glb                  # mesh (.glb) or point cloud (.ply, .pcd)
python run.py path/to/object.glb --num_views 3    # slower, more accurate
```

The result goes to `outputs/<name>/`: the canonicalized shape, its pose (`pose.json`) and the selected view.
`--front_correction` turns on the optional front correction, which helps on meshes.
Settings are in `configs/canis.yaml`.

## Evaluation on Toys4K

Convert [Toys4K](https://github.com/rehg-lab/lowshot-shapebias/tree/main/toys4k) to GLB files named
`<object>.glb` (e.g. `airplane_000.glb`). The annotations are in `evaluation/`.

```bash
python -m evaluation.run_toys4k --data_dir path/to/toys4k --output outputs/toys4k.jsonl [--num_views 3] [--front_correction]
python -m evaluation.score outputs/toys4k.jsonl
```

`--shard` and `--num_shards` split the run over several GPUs; pass all output files to `evaluation.score`.

Acc@30 (%) / median error in the paper:

| Setting | Mesh | Point cloud |
|---|---|---|
| 1 view | 76.7 / 7.4° | 68.9 / 9.5° |
| 1 view + front correction | 78.1 / 7.3° | 68.3 / 9.8° |
| 3 views | 79.2 / 6.6° | 73.0 / 7.8° |
| 3 views + front correction | 80.3 / 6.5° | 71.8 / 8.1° |

## Training

CANIS trains the sparse-structure flow of TRELLIS-OA and the view selector on orientation-aligned 3D assets,
listed in a manifest (see `training/common.py`). The generator is trained with `prepare_generator_data.py`,
`dedupe_toys4k.py` and `train_generator.py`, which uses the [TRELLIS](https://github.com/microsoft/TRELLIS) trainer
with the settings in `training/configs/ss_flow.json`. The view selector is trained with `make_selector_data.py`
and `train_selector.py`. Each script shows its commands at the top and with `--help`.

`experiments/latent_rotation.py` runs the experiment of Supp. Table S3.

## Acknowledgements

This code builds on [TRELLIS](https://github.com/microsoft/TRELLIS),
[TRELLIS-OA](https://github.com/YichongLu/Orientation_Matters), [DINOv2](https://github.com/facebookresearch/dinov2),
[FCGF](https://github.com/chrischoy/FCGF) and [MAC](https://github.com/zhangxy0517/3D-Registration-with-Maximal-Cliques).
Code in `third_party/` keeps its original license.
