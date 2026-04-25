import os
import zipfile
import tensorflow as tf
from .drive_utils import download_file_from_drive

DATASET_DRIVE_FILE_ID = "1BChj_UQn_zIsCW8pXORAIMBk3KV65YRs"
DATASET_ZIP_NAME = "archive (15).zip"

def load_and_preprocess_image(file_path, target_size=(64, 64)):
    """Read, decode, resize, normalize (0-1) and convert to grayscale."""
    raw = tf.io.read_file(file_path)
    img = tf.image.decode_jpeg(raw, channels=1)
    img = tf.image.resize(img, target_size)
    img = tf.cast(img, tf.float32) / 255.0
    return img

def inject_gaussian_noise(image, noise_std=0.2):
    """Add Gaussian noise and clip to [0,1]."""
    noise = tf.random.normal(tf.shape(image), mean=0.0, stddev=noise_std)
    noisy = tf.clip_by_value(image + noise, 0.0, 1.0)
    return noisy

def create_dataset(data_root, batch_size=32, image_size=(64, 64),
                   use_noisy=False, noise_std=0.2, shuffle_buffer=1000):
    """
    Build a tf.data.Dataset from the Medical MNIST folder.
    """
    if not os.path.exists(data_root):
        print(f"Data not found at {data_root}. Downloading from Google Drive...")
        os.makedirs(data_root, exist_ok=True)                    
        zip_path = os.path.join(data_root, DATASET_ZIP_NAME)    
        download_file_from_drive(DATASET_DRIVE_FILE_ID, zip_path)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_root)                        
        os.remove(zip_path)
        print("Download and extraction complete.")

    subdirs = [d for d in os.listdir(data_root) 
               if os.path.isdir(os.path.join(data_root, d))]
    if subdirs:
        pattern = os.path.join(data_root, '*', '*.jpeg')   
    else:
        pattern = os.path.join(data_root, '*.jpeg')

    dataset = tf.data.Dataset.list_files(pattern, shuffle=True)

    def map_fn(file_path):
        clean = load_and_preprocess_image(file_path, image_size)
        if use_noisy:
            noisy = inject_gaussian_noise(clean, noise_std)
            return noisy, clean
        return clean, clean

    dataset = dataset.map(map_fn, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.shuffle(shuffle_buffer).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset