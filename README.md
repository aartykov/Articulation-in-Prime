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

To visualize the fitted superquadrics and part segmentaiton run

```bash
python visualize.py 
```

## 4. Evaluate
If the optimization predicts more than 2 parts, please, set --motion_th properly to filter the excessive parts or rerun the optimization with different hyperparameters.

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

# Licence

The paper is released under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

This code repository does not include a license file yet.


