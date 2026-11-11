# Medical Image Autoencoders: AE & VAE

Representation learning on medical images with a **convolutional Autoencoder (AE)** and a **Variational Autoencoder (VAE)**, built in TensorFlow with a `tf.data` input pipeline. The project compares how the two models reconstruct images, how their latent spaces are structured, and what each can be used for: compression, generation, and denoising.

## Highlights

- **Standard AE** for high-fidelity reconstruction (MSE loss).
- **VAE** with a probabilistic latent space, reparameterization trick, and a custom `train_step` that tracks total, reconstruction (BCE), and KL losses separately.
- **Denoising AE** trained on Gaussian-noised inputs against clean targets.
- **Latent space analysis**: 2D and 3D PCA projections of the 32-D latent codes.
- **Sample generation** by decoding vectors drawn from N(0, I).
- Modular layout: data, models, visualisation, and training are fully separated.
- Dataset is downloaded and extracted automatically on first run.

## Results

| Model | Epochs | Final loss |
|---|---|---|
| Autoencoder | 10 | MSE 0.0044 (from 0.0117) |
| Denoising AE (noise std 0.2) | 15 | MSE 0.0048 (from 0.0131) |
| VAE | 10 | KL term stable at ~32-34; reconstruction term dominates the total |

### Reconstruction
![AE reconstruction](output_plots/ae_reconstruction.png)
![VAE reconstruction](output_plots/vae_reconstruction.png)

The AE reconstructs images almost exactly. The VAE output is slightly blurrier, which is the cost of regularizing the latent space.

### Latent space (PCA of the 32-D codes)
| AE | VAE |
|---|---|
| ![AE latent 2D](output_plots/ae_latent_2d.png) | ![VAE latent 2D](output_plots/vae_latent_2d.png) |

- **AE**: points form separated clusters with empty gaps between them, so the space is not continuous and sampling from it is not meaningful.
- **VAE**: points are compact and overlapping around the origin. The KL term pulls the posterior toward a standard normal, which fills the space and enables smooth interpolation. 3D versions are in `output_plots/`.

### Generation (VAE)
![VAE generated samples](output_plots/vae_generated.png)

Samples decoded from random latent vectors are recognizable as medical scans but are blurry and imperfect. Only the VAE can generate, since the AE latent space has no prior to sample from.

### Denoising
![Denoising results](output_plots/denoising_results.png)

Rows: clean, noisy input, denoised output. The model recovers the overall anatomy from heavily corrupted inputs; the output is smoother than the original and fine detail is lost.

### Loss curves
| AE | VAE | Denoising AE |
|---|---|---|
| ![AE loss](output_plots/ae_loss.png) | ![VAE loss](output_plots/vae_loss.png) | ![Denoise loss](output_plots/denoise_loss.png) |

Training converges smoothly with no sign of overfitting. The VAE curves separate total, reconstruction, and KL losses.

## Architecture

**Input**: 64x64 grayscale image, pixel values in [0, 1]. **Latent dimension**: 32.

| | Autoencoder | Variational Autoencoder |
|---|---|---|
| Encoder | Conv(32, 3x3, s2, ReLU) -> Conv(64, 3x3, s2, ReLU) -> Flatten -> Dense(32) | Same convolutions -> Flatten -> Dense(32) for `z_mean` and Dense(32) for `z_log_var` -> sampling layer |
| Latent | Deterministic vector | `z = mean + exp(0.5 * log_var) * epsilon`, epsilon ~ N(0, I) |
| Decoder | Dense(16*16*64) -> Reshape -> ConvT(64) -> ConvT(32) -> ConvT(1, sigmoid) | Identical |
| Loss | MSE | BCE reconstruction (summed over pixels) + KL divergence to N(0, I) |

**Why these choices**
- Both models share the same convolutional backbone so that differences in behavior come from the latent formulation and the loss, not from capacity.
- The VAE uses BCE because the decoder ends in a sigmoid and pixels are in [0, 1].
- Latent plots use the encoder mean (`z_mean`) for the VAE, not a random sample, so the projection is deterministic.

## Project structure

```
.
├── train.py                     # Entry point: trains AE, VAE, denoising AE and saves all plots
├── data_module/
│   ├── dataset_loader.py        # tf.data pipeline, preprocessing, noise injection
│   └── drive_utils.py           # Dataset download via gdown
├── models/
│   ├── standard_ae.py           # Autoencoder (encoder / decoder / full model)
│   └── variational_ae.py        # VAE with reparameterization and custom train_step
├── visualisation/
│   └── plotting.py              # Reconstructions, latent 2D/3D, generation, denoising, losses
├── output_plots/                # Generated figures
└── requirements.txt
```


### Configuration

Edit the constants at the top of `train.py`:

| Parameter | Default |
|---|---|
| `BATCH_SIZE` | 32 |
| `IMG_SIZE` | (64, 64) |
| `LATENT_DIM` | 32 |
| `EPOCHS_AE` / `EPOCHS_VAE` | 10 / 10 |
| `EPOCHS_DENOISE` | 15 |
| `NOISE_STD` | 0.2 |

## Data pipeline

Built entirely with `tf.data`: `list_files` -> parallel `map` (decode JPEG, resize, normalize, optional Gaussian noise with clipping) -> `shuffle` -> `batch` -> `prefetch(AUTOTUNE)`. For denoising, each element is a `(noisy, clean)` pair; otherwise `(clean, clean)`.

## Dataset

Medical MNIST: grayscale medical images across several anatomical categories (e.g. HeadCT, Hand, CXR), stored in one subfolder per class and resized to 64x64.

## Takeaways

- **AE**: best for compression and anomaly detection. Its low reconstruction error means anomalous inputs (for example a tumour) would produce a noticeably higher error.
- **VAE**: trades some sharpness for a structured, generative latent space, useful for data augmentation and exploring variations.
- **Denoising AE**: stays robust under heavy noise, with only a small loss increase over the clean AE (0.0048 vs 0.0044).

## Tech stack

Python, TensorFlow / Keras, NumPy, scikit-learn (PCA), Matplotlib, gdown.

## Possible extensions

- Weight the KL term (beta-VAE) to study the reconstruction vs. disentanglement trade-off.
- Latent interpolation between classes.
- Use reconstruction error for anomaly detection on held-out pathologies.
- Add a train/validation split and quantitative metrics (SSIM, PSNR).
