<h1 align="center" style="margin-bottom: 0;">Articulation in Prime: Primitive-Based Articulated Object Understanding from a Single Casual Video</h1>
<p align="center" style="margin-top: 0.4em; margin-bottom: 0;">
  <a href="https://aartykov.github.io/">Arslan Artykov</a>,
  Tom Ravaud,
  <a href="https://nviolante25.github.io/">Nicolás Violante</a>,
  <a href="https://vincentlepetit.github.io/">Vincent Lepetit</a>
</p>
<p align="center" style="margin-top: 0.2em; margin-bottom: 0;">
  LIGM, CNRS, Univ Gustave Eiffel, ENPC, Institut Polytechnique de Paris, France
</p>
<h3 align="center" style="margin-top: 0.6em;">NeurIPS 2026</h3>

<p align="center">
  <a href="https://aartykov.github.io/Articulation-in-Prime/"><img src="docs/assets/project-page-badge.svg" alt="Project Page" height="36"></a>
  &nbsp;
  <a href="https://arxiv.org/abs/2605.18645"><img src="docs/assets/paper-badge.svg" alt="Paper" height="36"></a>
  &nbsp;
  <a href="https://huggingface.co/datasets/artykov96/Articulation_in_Prime_Dataset"><img src="docs/assets/dataset-badge.svg" alt="Dataset" height="36"></a>
</p>


# 🔍 Overview
Articulation in Prime predicts joint parameters and part segmentation from a processed monocular video captured with freely moving camera around an articulated object. It discovers articulated parts by fitting and tracking superquadric primitives over the frames. The observed points are first softly assigned to superquadrics, then superquadrics are assigned to the parts.

<p align="center">
  <img src="docs/assets/res_slid_box.webp" width="48%" alt="Sliding box result">
  &nbsp;
  <img src="docs/assets/res_excavator.webp" width="48%" alt="Excavator result">
</p>

# 🚀 Quickstart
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


pip install -r requirements.txt

# 2) Packages that must match your PyTorch/CUDA build
pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable"
pip install "git+https://github.com/NVlabs/nvdiffrast.git@v0.3.3"
```



Sanity check:

```bash
python -c "import torch, pytorch3d, nvdiffrast, tyro, viser; print(torch.__version__, torch.cuda.is_available())"
```

## 2. Prepare Dataset

### Download our AiP Dataset

```bash
# installs into ./data  (sequences like oven_101917/, fridge_10905/ ...)
hf download artykov96/Articulation_in_Prime_Dataset --repo-type dataset --local-dir data
```

Dataset page: [artykov96/Articulation_in_Prime_Dataset](https://huggingface.co/datasets/artykov96/Articulation_in_Prime_Dataset)

Training needs at least `points_world_normalized.npy`, `scene_flow.npy`, `cam_poses.npy`, `intrinsic_matrix.npy`, and `scale_center.npz` per sequence.

### Or build a custom sequence from PartNet-Mobility objects

1. Render RGB, depth, and binary object masks with `dataset/render_data.py`
2. Process the rendered data and create a normalized point cloud sequence with `dataset/process_data.py`

### Real-world sequences

To run AiP on real-world sequences, first estimate a world pointmap and camera parameters with an off-the-shelf geometric foundation model (e.g. VGGT), object masks with SAM2, and scene flow with GMSF. Then process the raw data with:

```bash
python dataset/process_real_data.py --data_path /path/to/sequence
```

`process_real_data.py` expects `pointmap.npy`, `masks/*.png`, and `camera/*.npz` per sequence. After processing the data, run GMSF on the normalized point cloud sequence.

## 3. Run Training
Create a config file similar to `configs/oven.yaml`, then:

```bash
python train.py --config configs/oven.yaml
```

Visualize fitted superquadrics and part segmentation:

```bash
python visualize.py --exp_name oven --run_id 0
```

<p align="center">
  <img src="docs/assets/point_cloud.webp" width="720" alt="Point cloud visualization">
</p>

## 4. Evaluate
If the optimization predicts more than 2 parts, set `--motion_th` to filter extras, or rerun with different hyperparameters.

```bash
python evaluate/eval.py \
    --run_id 0 \
    --epoch 9900 \
    --exp_name oven \
    --output_path logs \
    --data_path data/oven_101917 \
    --save_pred_joints \
    --motion_th 0.2
```

# 📝 Citation

If you use Articulation in Prime in your research, please cite:

```bibtex
@inproceedings{artykov2026AiP,
  title={Articulation in Prime: Primitive-Based Articulated Object Understanding from a Single Casual Video},
  author={Artykov, Arslan and Ravaud, Tom and Violante, Nicolás and Lepetit, Vincent},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026}
}
```

# 📄 License

The code in this repository is released under the [MIT License](LICENSE).

The paper is released under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
