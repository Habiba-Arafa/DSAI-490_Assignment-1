import os
import tensorflow as tf
from data_module.dataset_loader import create_dataset
from models.standard_ae import build_standard_ae
from models.variational_ae import build_variational_ae
from visualisation.plotting import (
    display_reconstruction, display_generated_samples,
    visualize_latent_2d, visualize_latent_3d,
    display_denoising, plot_loss_curves
)

#  Configuration 
DATA_ROOT = "./medical_mnist_dataset"
BATCH_SIZE = 32
IMG_SIZE = (64, 64)
LATENT_DIM = 32
EPOCHS_AE = 10
EPOCHS_VAE = 10
EPOCHS_DENOISE = 15
NOISE_STD = 0.2
OUTPUT_DIR = "./output_plots"        

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Create clean dataset
    print("Load dataset")
    clean_ds = create_dataset(DATA_ROOT, batch_size=BATCH_SIZE,
                              image_size=IMG_SIZE, use_noisy=False)
    
    # 2. Build and train standard AE
    print("\n  Standard Autoencoder")
    ae, ae_enc, ae_dec = build_standard_ae(input_shape=(64,64,1), latent_dim=LATENT_DIM)
    ae.compile(optimizer='adam', loss='mse')
    history_ae = ae.fit(clean_ds, epochs=EPOCHS_AE, verbose=1)
    
    # 3. Build and train VAE
    print("\n Variational Autoencoder")
    vae, vae_enc, vae_dec = build_variational_ae(input_shape=(64,64,1), latent_dim=LATENT_DIM)
    vae.compile(optimizer='adam')   # loss is handled inside train_step
    history_vae = vae.fit(clean_ds, epochs=EPOCHS_VAE, verbose=1)
    
    # 4. Visualisations for AE 
    display_reconstruction(ae, clean_ds, title="AE: Reconstructions",
                           save_dir=OUTPUT_DIR, filename="ae_reconstruction.png")
    visualize_latent_2d(ae_enc, clean_ds, is_vae=False, title="AE: Latent space (2D)",
                        save_dir=OUTPUT_DIR, filename="ae_latent_2d.png")
    visualize_latent_3d(ae_enc, clean_ds, is_vae=False, title="AE: Latent space (3D)",
                        save_dir=OUTPUT_DIR, filename="ae_latent_3d.png")
    plot_loss_curves(history_ae, is_vae=False, title="AE Training Loss",
                     save_dir=OUTPUT_DIR, filename="ae_loss.png")
    
    # 5. Visualisations for VAE 
    display_reconstruction(vae, clean_ds, title="VAE: Reconstructions",
                           save_dir=OUTPUT_DIR, filename="vae_reconstruction.png")
    visualize_latent_2d(vae_enc, clean_ds, is_vae=True, title="VAE: Latent space (2D)",
                        save_dir=OUTPUT_DIR, filename="vae_latent_2d.png")
    visualize_latent_3d(vae_enc, clean_ds, is_vae=True, title="VAE: Latent space (3D)",
                        save_dir=OUTPUT_DIR, filename="vae_latent_3d.png")
    plot_loss_curves(history_vae, is_vae=True, title="VAE Training Loss",
                     save_dir=OUTPUT_DIR, filename="vae_loss.png")
    display_generated_samples(vae_dec, LATENT_DIM, num_samples=5,
                              title="VAE: Generated samples",
                              save_dir=OUTPUT_DIR, filename="vae_generated.png")
    
    # 6. Denoising task 
    print("\n Denoising Autoencoder ")
    noisy_ds = create_dataset(DATA_ROOT, batch_size=BATCH_SIZE,
                              image_size=IMG_SIZE, use_noisy=True, noise_std=NOISE_STD)
    denoise_ae, _, _ = build_standard_ae(input_shape=(64,64,1), latent_dim=LATENT_DIM)
    denoise_ae.compile(optimizer='adam', loss='mse')
    history_denoise = denoise_ae.fit(noisy_ds, epochs=EPOCHS_DENOISE, verbose=1)
    
    display_denoising(denoise_ae, noisy_ds, num_examples=5,
                      title="Denoising autoencoder results",
                      save_dir=OUTPUT_DIR, filename="denoising_results.png")
    plot_loss_curves(history_denoise, is_vae=False, title="Denoising AE Loss",
                     save_dir=OUTPUT_DIR, filename="denoise_loss.png")
    
    print(f"\n plots saved to : {OUTPUT_DIR}")

if __name__ == "__main__":
    main()