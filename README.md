# CANIS: Generation-Assisted 3D Canonicalization via an Image-Semantic Bridge

[Paper](https://arxiv.org/abs/2608.07256) | [Project page](https://kenkenzaii.github.io/canis_page/) | [Pretrained weights](https://huggingface.co/Kendong/CANIS)

CANIS automatically aligns 3D meshes and point clouds to a common orientation, with **+Y up** and **+X front**.
Use it to orient arbitrarily rotated 3D assets without a category label or a reference model.
It saves the aligned geometry and the rotation, center, and scale used to transform the input.

## News

- [2026.12] 🔥 We have publicly released the official CANIS implementation, including training and inference code, evaluation scripts, and pretrained model weights.

  [Code](https://github.com/Kenkenzaii/canis_official) | [Model Weights](https://huggingface.co/Kendong/CANIS)

![Toys4K objects in random poses, canonicalized by CANIS](assets/teaser.gif)

## Installation

Linux, an NVIDIA GPU with 24 GB, Python 3.10, PyTorch 2.4.0 and CUDA 11.8.

1. Install [PyTorch 2.4.0](https://pytorch.org/get-started/previous-versions/),
   [PyTorch3D 0.7.9](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md) and
   [MinkowskiEngine 0.5.4](https://github.com/NVIDIA/MinkowskiEngine).
2. `pip install -r requirements.txt`
3. Download the [checkpoints](https://huggingface.co/Kendong/CANIS) into `checkpoints/` (`hf download Kendong/CANIS --local-dir checkpoints`). DINOv2 is downloaded on the first run.

## Usage

```bash
python run.py path/to/object.glb                                    # mesh (.glb) or point cloud (.ply, .pcd)
python run.py path/to/object.glb --num_views 3 --front_correction   # recommended for meshes
python run.py path/to/cloud.ply --num_views 3                       # recommended for point clouds
```

The result goes to `outputs/<name>/`: the canonicalized shape (scaled to the unit sphere), its pose (`pose.json`)
and the selected view.

- `--num_views 3` runs CANIS from the three top-ranked views and keeps the pose with the best registration score.
- `--front_correction` checks the front direction with a separate model. It helps on meshes, not on point clouds.
- `--shape_guidance` adds the optional shape-guided second pass (Supp. Sec. S1.6). It is slower.

Settings are in `configs/canis.yaml`.

## Batch processing

To align a folder of 3D assets, run the following command from the repository root.
CANIS searches subdirectories for GLB meshes and PLY or PCD point clouds and loads the model once per worker.

```bash
python batch_canonicalize.py --input_dir ./assets_in --output_dir ./aligned --num_views 3
```

For example, `assets_in/chairs/01.glb` produces `aligned/chairs/01.glb/canonical.glb`,
`pose.json`, `selected_view.png`, and a completion record. Keeping the extension in the directory
name lets `01.ply` and `01.glb` coexist. Input files are left unchanged.

- Use `--dry_run` to list inputs without loading weights. The inference options above also work in batch mode.
- Rerun the same command to resume. CANIS skips completed outputs when input and checkpoint file metadata,
  configuration and inference options match. Use `--overwrite` to recompute all results.
- If an input fails, CANIS continues with the next file and exits with status 1 after the batch.
  Check `failures-0.jsonl` in the output directory for errors from the latest run.

For multiple GPUs, start one worker per GPU with a distinct zero-based shard index.
Keep the input list fixed during the run. Each worker writes its own failure log.

```bash
CUDA_VISIBLE_DEVICES=0 python batch_canonicalize.py --input_dir assets_in --output_dir aligned --num_shards 2 --shard 0 &
CUDA_VISIBLE_DEVICES=1 python batch_canonicalize.py --input_dir assets_in --output_dir aligned --num_shards 2 --shard 1 &
wait
```

## Evaluation on Toys4K

Convert [Toys4K](https://github.com/rehg-lab/lowshot-shapebias/tree/main/toys4k) to GLB files named
`<object>.glb` (e.g. `airplane_000.glb`). The annotations are in `evaluation/`.

```bash
python -m evaluation.run_toys4k --data_dir path/to/toys4k --output outputs/toys4k.jsonl [--num_views 3] [--front_correction] [--shape_guidance]
python -m evaluation.score outputs/toys4k.jsonl
```

`--shard` and `--num_shards` split the run over several GPUs; pass all output files to `evaluation.score`.

Acc@30 (%) / median error in the paper (Table I; `--shape_guidance` from Supp. Table S6):

| Setting | Mesh | Point cloud |
|---|---|---|
| top-1 | 76.4 / 7.9° | 68.7 / 10.2° |
| top-1, `--front_correction` | 77.8 / 7.8° | 68.1 / 10.5° |
| top-1, `--shape_guidance` | 76.7 / 7.4° | 68.9 / 9.5° |
| top-3 (`--num_views 3`) | 79.0 / 6.7° | 72.6 / 8.2° |
| top-3, `--front_correction` | 80.0 / 6.6° | 71.2 / 8.4° |
| top-3, `--shape_guidance` | 79.2 / 6.6° | 73.0 / 7.8° |

## Training

CANIS trains the sparse-structure flow of TRELLIS-OA and the view selector on orientation-aligned 3D assets,
listed in a manifest (see `training/common.py`). The generator is trained with `prepare_generator_data.py`,
`dedupe_toys4k.py` and `train_generator.py`, which uses the [TRELLIS](https://github.com/microsoft/TRELLIS) trainer
with the settings in `training/configs/ss_flow.json`. The view selector and the front-correction model (`--stage front`)
are trained with `make_selector_data.py` and `train_selector.py`. Each script shows its commands at the top and
with `--help`.

`experiments/latent_rotation.py` runs the experiment of Supp. Table S3.

## Acknowledgements

This code builds on [TRELLIS](https://github.com/microsoft/TRELLIS),
[TRELLIS-OA](https://github.com/YichongLu/Orientation_Matters), [DINOv2](https://github.com/facebookresearch/dinov2),
[FCGF](https://github.com/chrischoy/FCGF) and [MAC](https://github.com/zhangxy0517/3D-Registration-with-Maximal-Cliques).
Code in `third_party/` keeps its original license.
