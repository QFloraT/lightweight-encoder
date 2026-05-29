# Lightweight SMPL-X Encoder for Real-Time 3D Clothed Human Reconstruction

This repository contains the code for the paper:

**"Real-Time 3D Clothed Human Reconstruction via Lightweight SMPL-X Parameter Estimation"**  
Fengting Qin, Liang Song — Fudan University  
*Journal of Real-Time Image Processing (JRTIP), 2025*

---

## Overview

We replace the heavyweight PIXIE estimator in [ECON](https://github.com/YuliangXiu/ECON) with a lightweight MobileNetV3-Large encoder, reducing upstream inference latency from ~100ms to **6.32ms (158 FPS)** while preserving ECON's downstream reconstruction quality.

![Pipeline](assets/pipeline.png)

---

## Key Results

| Method | Params | FLOPs | Latency | FPS |
|--------|--------|-------|---------|-----|
| PIXIE (ECON) | ~100M | ~18.0G | ~100ms | ~10 |
| EfficientNet-B0 | 5.3M | 0.39G | 8.1ms | 123 |
| **Ours (MobileNetV3-L)** | **36.75M** | **1.24G** | **6.32ms** | **158** |

---

## Repository Structure

```
lightweight-encoder/
├── mobilenet_encoder.py   # Model architecture (SMPLXEncoder)
├── train_encoder.py       # Training script on BEDLAM dataset
├── eval_bedlam.py         # Validation set evaluation
├── make_loss_curve.py     # Plot training loss curves
└── README.md
```

---

## Requirements

```bash
pip install torch torchvision
pip install smplx
pip install thop
pip install matplotlib pandas
```

This code is designed to work with [ECON](https://github.com/YuliangXiu/ECON). Please set up the ECON environment first.

---

## Training

### 1. Prepare BEDLAM dataset

Download the [BEDLAM](https://bedlam.is.tue.mpg.de/) dataset and place the `.npz` annotation files in:
```
/path/to/bedlam/all_npz_12_training/
```

### 2. Train the encoder

```bash
python train_encoder.py
```

Training runs for 20 epochs on 6000 BEDLAM samples. Logs are saved to `train_log.csv`.

### 3. Plot loss curves

```bash
python make_loss_curve.py
```

---

## Evaluation

```bash
python eval_bedlam.py
```

Evaluates shape error (L2 in parameter space) on a held-out validation set of 999 samples.

---

## Integration with ECON

Our encoder is a drop-in replacement for PIXIE in ECON. After training:

```python
from mobilenet_encoder import SMPLXEncoder
import torch

model = SMPLXEncoder()
model.load_state_dict(torch.load('best_encoder.pth'))
model.eval()

# Input: (B, 3, 512, 512) RGB image
# Output: beta (B,10), theta (B,165), trans (B,4), disp (B,10475,3)
beta, theta, trans, disp = model(image)
```

Replace the PIXIE inference call in ECON's pipeline with the above to achieve real-time upstream estimation.

---

## Citation

If you find this work useful, please cite:

```bibtex
@article{qin2025lightweight,
  title={Real-Time 3D Clothed Human Reconstruction via Lightweight SMPL-X Parameter Estimation},
  author={Qin, Fengting and Song, Liang},
  journal={Journal of Real-Time Image Processing},
  year={2025}
}
```

---

## Acknowledgements

This work builds upon [ECON](https://github.com/YuliangXiu/ECON) and [BEDLAM](https://bedlam.is.tue.mpg.de/).  
Supported by National Key R&D Program of China (2024YFE0200700) and the Innovation Platform for Academicians of Hainan Province (YSPTZX202314).
