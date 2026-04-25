import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.decomposition import PCA
from mpl_toolkits.mplot3d import Axes3D

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def display_reconstruction(model, dataset, num_examples=5, title="Original vs Reconstructed", save_dir=None, filename="reconstruction.png"):
    images, _ = next(iter(dataset.take(1)))
    preds = model.predict(images[:num_examples], verbose=0)
    plt.figure(figsize=(12, 4))
    for i in range(num_examples):
        plt.subplot(2, num_examples, i+1)
        plt.imshow(images[i].numpy().squeeze(), cmap='gray')
        plt.axis('off')
        if i == 0:
            plt.ylabel("Original", fontsize=12)
        plt.subplot(2, num_examples, num_examples+i+1)
        plt.imshow(preds[i].squeeze(), cmap='gray')
        plt.axis('off')
        if i == 0:
            plt.ylabel("Reconstructed", fontsize=12)
    plt.suptitle(title, y=1.02)
    plt.tight_layout()
    if save_dir:
        ensure_dir(save_dir)
        plt.savefig(os.path.join(save_dir, filename), dpi=150, bbox_inches='tight')
    plt.close()  # close the figure to free memory

def display_generated_samples(decoder, latent_dim, num_samples=5, title="Generated samples", save_dir=None, filename="generated.png"):
    random_z = tf.random.normal(shape=(num_samples, latent_dim))
    generated = decoder.predict(random_z, verbose=0)
    plt.figure(figsize=(12, 2.5))
    for i in range(num_samples):
        plt.subplot(1, num_samples, i+1)
        plt.imshow(generated[i].squeeze(), cmap='gray')
        plt.axis('off')
    plt.suptitle(title)
    if save_dir:
        ensure_dir(save_dir)
        plt.savefig(os.path.join(save_dir, filename), dpi=150, bbox_inches='tight')
    plt.close()

def visualize_latent_2d(encoder, dataset, is_vae=False, title="2D Latent space", save_dir=None, filename="latent_2d.png"):
    images, _ = next(iter(dataset.unbatch().batch(2000).take(1)))
    if is_vae:
        z_mean, _, _ = encoder.predict(images, verbose=0)
        latent = z_mean
    else:
        latent = encoder.predict(images, verbose=0)
    if latent.shape[1] > 2:
        pca = PCA(n_components=2)
        latent_2d = pca.fit_transform(latent)
        xlabel, ylabel = "PC1", "PC2"
    else:
        latent_2d = latent
        xlabel, ylabel = "z[0]", "z[1]"
    plt.figure(figsize=(8,6))
    plt.scatter(latent_2d[:,0], latent_2d[:,1], s=10, alpha=0.6, edgecolors='none')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.3)
    if save_dir:
        ensure_dir(save_dir)
        plt.savefig(os.path.join(save_dir, filename), dpi=150, bbox_inches='tight')
    plt.close()

def visualize_latent_3d(encoder, dataset, is_vae=False, title="3D Latent space", save_dir=None, filename="latent_3d.png"):
    try:
        images, _ = next(iter(dataset.unbatch().batch(2000).take(1)))
        if is_vae:
            z_mean, _, _ = encoder.predict(images, verbose=0)
            latent = z_mean
        else:
            latent = encoder.predict(images, verbose=0)
        if latent.shape[1] > 3:
            pca = PCA(n_components=3)
            latent_3d = pca.fit_transform(latent)
        elif latent.shape[1] == 3:
            latent_3d = latent
        else:
            latent_3d = np.pad(latent, ((0,0), (0, 3-latent.shape[1])), constant_values=0)
        fig = plt.figure(figsize=(9,7))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(latent_3d[:,0], latent_3d[:,1], latent_3d[:,2], s=8, alpha=0.6, c='steelblue')
        ax.set_xlabel("PC1" if latent.shape[1]>3 else "dim1")
        ax.set_ylabel("PC2" if latent.shape[1]>3 else "dim2")
        ax.set_zlabel("PC3" if latent.shape[1]>3 else "dim3")
        ax.set_title(title)
        if save_dir:
            ensure_dir(save_dir)
            plt.savefig(os.path.join(save_dir, filename), dpi=150, bbox_inches='tight')
        plt.close()
    except Exception as e:
        print(f"Warning: Could not generate 3D plot - {e}")

def display_denoising(model, noisy_dataset, num_examples=5, title="Denoising performance", save_dir=None, filename="denoising.png"):
    noisy_batch, clean_batch = next(iter(noisy_dataset.take(1)))
    denoised = model.predict(noisy_batch[:num_examples], verbose=0)
    plt.figure(figsize=(15, 3*num_examples))
    for i in range(num_examples):
        plt.subplot(3, num_examples, i+1)
        plt.imshow(clean_batch[i].numpy().squeeze(), cmap='gray')
        plt.axis('off')
        if i == 0:
            plt.ylabel("Clean", fontsize=12)
        plt.subplot(3, num_examples, num_examples+i+1)
        plt.imshow(noisy_batch[i].numpy().squeeze(), cmap='gray')
        plt.axis('off')
        if i == 0:
            plt.ylabel("Noisy", fontsize=12)
        plt.subplot(3, num_examples, 2*num_examples+i+1)
        plt.imshow(denoised[i].squeeze(), cmap='gray')
        plt.axis('off')
        if i == 0:
            plt.ylabel("Denoised", fontsize=12)
    plt.suptitle(title)
    plt.tight_layout()
    if save_dir:
        ensure_dir(save_dir)
        plt.savefig(os.path.join(save_dir, filename), dpi=150, bbox_inches='tight')
    plt.close()

def plot_loss_curves(history, is_vae=False, title="Training curves", save_dir=None, filename="loss_curve.png"):
    plt.figure(figsize=(8,5))
    if is_vae:
        plt.plot(history.history['loss'], label='Total loss', linewidth=2)
        plt.plot(history.history['reconstruction_loss'], '--', label='Reconstruction loss')
        plt.plot(history.history['kl_loss'], ':', label='KL loss')
    else:
        plt.plot(history.history['loss'], label='MSE loss', linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    if save_dir:
        ensure_dir(save_dir)
        plt.savefig(os.path.join(save_dir, filename), dpi=150, bbox_inches='tight')
    plt.close()