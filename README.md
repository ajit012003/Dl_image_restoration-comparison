"""# Dl_image_restoration-comparison

This repository (GitHub: `ajit012003/Dl_image_restoration-comparison`) contains a controlled benchmark of four autoencoder architectures for image denoising on the BSDS500 dataset. The goal is to understand how different encoder–decoder information flows (Shallow AE, Conv AE, SegNet, UNet) impact restoration quality under the same data, noise, and training setup.

---

## 1. Project overview

- **Task:** Reconstruct clean images from noisy inputs (image denoising).  
- **Architectures compared:**
  - Shallow dense autoencoder (flatten + dense bottleneck)  
  - Convolutional autoencoder (conv + deconv)  
  - SegNet‑style encoder–decoder (max‑pool indices for unpooling)  
  - UNet‑style encoder–decoder (symmetric skip connections)
- **Use case:** Image restoration / preprocessing before segmentation, detection, or other vision tasks.

Key question: **Which basic encoder–decoder design preserves spatial information best for practical denoising?**

---

## 2. Dataset and noise

- **Dataset:** BSDS500  
  - 200 train / 100 validation / 200 test images  
  - All resized to **128×128×3** and normalized to **[0, 1]**

- **Noise model:** Additive White Gaussian Noise (AWGN) with σ = 25 (0–255 scale).  
  - Clean image X → noisy Y = X + N(0, σ²)  
  - Noise is generated on‑the‑fly:
    - `createnoisydat()` for arrays  
    - `createnoisydataset()` for full train/val/test splits

---

## 3. Model designs (short)

- **Shallow Dense AE**
  - Flatten → dense bottleneck → dense → reshape.
  - Very small and fast but destroys spatial locality → strong blur, loss of detail.

- **Convolutional AE**
  - Encoder: Conv2D + ReLU (+ BatchNorm), downsampling via stride/pooling.  
  - Decoder: Conv2DTranspose / UpSampling2D.  
  - Preserves local structure, clearly better than the shallow model, still limited by compression.

- **SegNet‑style**
  - Encoder: Conv + MaxPooling2D, storing pooling indices.  
  - Decoder: Unpooling using those indices, then convolutions.  
  - Strong boundary/contour recovery; interiors slightly oversmoothed.

- **UNet‑style**
  - Multi‑scale encoder with pooling.  
  - Decoder with symmetric skip connections (concatenate encoder features at each scale).  
  - Best overall: sharp edges + fine textures with only a small extra compute cost.

---

## 4. Training and evaluation

**Common training setup:**

- Optimizer: Adam  
- Loss: Mean Squared Error (MSE)  
- Epochs: ≈ 50 (EarlyStopping + ReduceLROnPlateau)  
- Batch size: 8  
- Data: 200 / 100 / 200 (train / val / test)  
- Callbacks:
  - EarlyStopping on `val_loss`  
  - ReduceLROnPlateau (`val_loss`, factor 0.5, min lr 1e‑6)  
  - ModelCheckpoint (best `.keras` weights)

**Evaluation metrics:**

- PSNR (higher is better)  
- SSIM (higher is better)  
- MSE / MAE (lower is better)  
- Inference time (ms per image)

A helper like `evalmodelfull()` runs inference on noisy test images, computes per‑image metrics, and aggregates statistics.

---

## 5. Main results (typical)

On BSDS500 with AWGN σ = 25, a representative run gives:

- Shallow AE: PSNR ≈ 24.5 dB, SSIM ≈ 0.70, ~0.21 ms/img  
- Conv AE: PSNR ≈ 26.2 dB, SSIM ≈ 0.78, ~1.15 ms/img  
- SegNet: PSNR ≈ 28.6 dB, SSIM ≈ 0.85, ~1.28 ms/img  
- UNet: PSNR ≈ 30.1 dB, SSIM ≈ 0.91, ~1.35 ms/img  

Performance increases consistently from Shallow → Conv → SegNet → UNet, both numerically and visually.

---

## 6. Repository structure

PROJECT_ROOT/  
├── Dl_image_restoration_comparison-1.ipynb   # main notebook  
├── dl_image_restoration_comparison-1.py      # exported script  

Main components:

- **Data utilities:** `Dataset` dataclass, `loaddata()`, `loaddataset()`, `createnoisydat()`, `createnoisydataset()`  
- **Models:** Shallow AE, Conv AE, SegNet‑style, UNet builder functions/classes  
- **Training:** tf.data pipelines, shared callbacks, per‑model training loops  
- **Evaluation & plots:** `safepredict()`, `evalmodelfull()`, and Original / Noisy / Reconstructed visualizations

---

## 7. How to run

### Environment


### Run via notebook

- Open `Dl_image_restoration_comparison-1.ipynb`.  
- Run cells in order: config → data + noise → models → training → evaluation.

### Run via script

- Open `dl_image_restoration_comparison-1.py` or run:


The script trains the selected models, prints metrics, and can save `.keras` weights under `models/`.

---

## 8. Takeaways

- Preserving spatial information in the encoder–decoder path is crucial for denoising performance.  
- UNet with symmetric skip connections offers the best balance between detail preservation and inference cost, and serves as a strong baseline for pixel‑wise image restoration.  
- The codebase is easy to extend with perceptual/GAN losses, real‑noise datasets, and advanced architectures (ResUNet, attention, transformers like SwinIR/Restormer).

"""
