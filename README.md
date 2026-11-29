# QuickSuperResolutionLab

Fast single-image super-resolution (x4): upsample 32x32 patches to 128x128 while staying well within real-time (30 fps) inference.

Lab 7 of the course "Deep Learning & its applications" at TCD.

![Bicubic interpolate vs model vs ground truth](one_prediction.png) 

## Model
`SuperResolutionModel` ([models.py](models.py)) is a small residual CNN (~0.94M parameters):

- a 3x3 conv head to 64 channels,
- 12 residual blocks with a long skip connection,
- a transposed-convolution x4 upsampler added on top of a bicubic upsampling of the input (initialised to zero, so training starts exactly from bicubic).

It is trained with a combined loss: L1 on RGB + extra L1 on luminance (the eye is more sensitive to it) + an SSIM term on luminance.
The combined loss have been added after testing the L1 Loss alone, which produced better PSNR but poorer SSIM. The combined loss produced better SSIM while keeping PSNR high.

## Results (validation set)

| Model | PSNR (dB) | SSIM (luma) | Params | GPU time / patch |
|---|---|---|---|---|
| Bicubic | 25.60 | - | 0 | - |
| QuickSRNetLarge (pretrained) | 26.72 | 0.7208 | 435,888 | 1.09 ms |
| SwinIR-S (pretrained) | 26.80 | 0.7241 | 929,628 | 46.49 ms |
| SwinIR-M (pretrained) | 26.95 | 0.7293 | 11,900,199 | 70.43 ms |
| **This model** | **26.99** | **0.7515** | 937,283 | 1.77 ms |

Test set: 27.00 dB PSNR (bicubic 25.57 dB), SSIM 0.7515. On CPU the model runs at ~29 ms per patch (~35 fps).

This results have to be taken with a grain of salt, as the dataset is small and the model is trained on it contrary to SwinIR & QuickSRNetLarge which are pretrained on larger and different datasets.

This model have been chosen because in Lab7 in the course "Deep Learning & its applications" at TCD, it was the best performing model in terms of PSNR and SSIM on the grading set. Some others models reached 27.1 db PSNR on our validation but smaller PSNR on the grading set.

## To take this further

- Try to add attention or a transformer block to the model.
- Try distilling a larger model (e.g. SwinIR) into this one.
- Try to train on a larger dataset (e.g. DIV2K) and see if the model can reach 28 dB PSNR.

This may be done in the next few months but for now the result is already quite good for a model that is so small, portable and fast. 

## Setup
```bash
pip install -r requirements.txt   # install the CUDA build of PyTorch from pytorch.org if you have an NVIDIA GPU
```
Put the dataset at `data/dataset.npz` (key `hr_images`, shape `(N, 128, 128, 3)`, `uint8`), then open `Lab 7.ipynb` from the repository root and run it. Generated splits, pretrained weights for the comparisons and the SwinIR code are stored in `data/`, which is git-ignored.

## Files
- `Lab 7.ipynb` – data preparation, training, comparisons and evaluation
- `models.py` – model definition
- `model.pth` – final weights (state dict)
- `model_*.pth`, `best_model_atm.pth` – weights from other experiments
