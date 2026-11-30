---
license: cc-by-4.0
task_categories:
  - other
tags:
  - articulation
  - 3d
  - rgb-d
  - partnet-mobility
pretty_name: Articulation in Prime Dataset
---

# Articulation in Prime Dataset

Companion dataset for [Articulation in Prime](https://aartykov.github.io/Articulation-in-Prime/) (NeurIPS 2026).

## Contents

Synthetic AiP-synth sequences rendered from the PartNet-Mobility objects.

Each synthetic sequence folder (e.g. `oven_101917/`) typically includes:

- `points_world_normalized.npy` — sampled world points + part ids `(T, N, 4)`
- `scene_flow.npy` — dense scene flow `(T, N, 3)`
- `cam_poses.npy`, `intrinsic_matrix.npy`, `scale_center.npz`
- `joint_data_gt_renamed.npz` - contains GT joint parameters (e.g. axis, pivot, joint type, states etc.)
- `grid_coords.npy` - contains pixel coordinates of sampled 3D points.
- `rgb/`, `depth/`, `mask/` (optional visualization assets)
- `point_tracks/` (optional)

## Download

```bash
hf download artykov96/Articulation_in_Prime_Dataset --repo-type dataset --local-dir data
```

## Citation

```bibtex
@inproceedings{artykov2026AiP,
  title={Articulation in Prime: Primitive-Based Articulated Object Understanding from a Single Casual Video},
  author={Artykov, Arslan and Ravaud, Tom and Violante, Nicolás and Lepetit, Vincent},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026}
}
```
