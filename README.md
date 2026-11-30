<h1 align="center" style="margin-bottom: 0;">Articulation in Prime: Primitive-Based Articulated Object Understanding from a Single Casual Video</h1>
<h3 align="center" style="margin-top: 0;">NeurIPS 2026</h3>

<p align="center">
  <a href="https://aartykov.github.io/Articulation-in-Prime/"><img src="docs/assets/project-page-badge.svg" alt="Project Page" height="36"></a>
  &nbsp;
  <a href="https://arxiv.org/abs/2605.18645"><img src="docs/assets/paper-badge.svg" alt="Paper" height="36"></a>
  &nbsp;
  <a href="https://huggingface.co/datasets"><img src="docs/assets/dataset-badge.svg" alt="Dataset" height="36"></a>
</p>


# Overview
AiP predicts joint parameters and part segmentation from a processed monocular video captured with freely moving camera around an articulated object. It discovers articulated parts by fitting and tracking superquadric primitives over the frames. The observed points are first softly assigned to superquadrics, then superquadrics are assigned to the parts.


# Quickstart
## 1. Install

**Requirements:** Linux, NVIDIA GPU, CUDA 12.x, Python 3.10.

```bash
git clone https://github.com/aartykov/Articulation-in-Prime.git
cd Articulation-in-Prime

conda create -n aip python=3.10 -y
conda activate aip

# 1) PyTorch (pick the CUDA build that matches your driver):
#    https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 2) Python deps used by this repo (not a dump of densetrack3d)
pip install -r requirements.txt

# 3) Packages that must match your PyTorch/CUDA build
pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable"
pip install "git+https://github.com/NVlabs/nvdiffrast.git@v0.3.3"
```

`requirements.txt` lists only packages **imported by AiP** (pinned to our `densetrack3d` versions). That conda env also holds many unrelated libs from other projects; those are intentionally omitted.

For headless SAPIEN rendering (`render_dataset/`), also:

```bash
# sudo usermod -aG render,video $USER   # then re-login
unset DISPLAY
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
```

Sanity check:

```bash
python -c "import torch, pytorch3d, nvdiffrast, tyro, viser; print(torch.__version__, torch.cuda.is_available())"
```

## 2. Prepare Dataset
Use our AiP-synth / AiP-real datasets, or build a custom sequence using the PartNet objects. First download the PartNet dataset and then create point cloud sequences:

1. Render with `render_dataset/render_data.py` .
2. Process with `render_dataset/process_data.py` to produce `points_world_normalized.npy`, `scene_flow.npy`, etc.
3. Point `data_id` / paths in your YAML config at that folder.

## 3. Run Training
Create a config similar to `configs/oven.yaml`, then:

```bash
python train.py --config configs/oven.yaml
```

Visualize fitted superquadrics and part segmentation:

```bash
python visualize.py --exp_name oven --run_id 1
```

## 4. Evaluate
If the optimization predicts more than 2 parts, set `--motion_th` to filter extras, or rerun with different hyperparameters.

```bash
python evaluate/eval.py \
    --run_id 0 \
    --epoch 9900 \
    --exp_name oven \
    --output_path logs \
    --data_path data/rendered_data/nips_data/oven_101917 \
    --save_pred_joints \
    --motion_th 0.2
```

# Citation

If you use Articulation in Prime in your research, please cite:

```bibtex
@inproceedings{artykov2026AiP,
  title={Articulation in Prime: Primitive-Based Articulated Object Understanding from a Single Casual Video},
  author={Artykov, Arslan and Ravaud, Tom and Violante, Nicolás and Lepetit, Vincent},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026}
}
```

# License

The paper is released under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

**This code repository does not include a `LICENSE` file yet.** Add one before going public (MIT or Apache-2.0 are common for research code).
