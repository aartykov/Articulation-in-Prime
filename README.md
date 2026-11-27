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
AiP predicts joint parameters and part segmentation from a processed monocular video captured with freely moving camera around an articulated object. It discovers articulated parts by fittig and tracking superquadric primitives over the frames. The observed points are first softly assigned to superquadrics, then superquadrics are assigned to the parts. 


# Quickstart
## 1. Install 


## 2. Prepare Dataset
You either use our Aip-synth and Aip-real dataset or run our method on a custom dataset.

## 3. Run Training
Please, create custom config file for each experiment similar to configs/oven.yaml.

```bash
python train.py --config configs/oven.yaml
```

## 4. Evaluate

```bash
python evaluate/eval.py 
```


