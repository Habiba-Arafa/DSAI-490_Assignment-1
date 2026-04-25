import tensorflow as tf
from tensorflow.keras import layers, models

def build_standard_ae(input_shape=(64,64,1), latent_dim=32):
    # Encoder
    encoder_input = layers.Input(shape=input_shape, name="enc_in")
    x = layers.Conv2D(32, 3, strides=2, activation='relu', padding='same')(encoder_input)
    x = layers.Conv2D(64, 3, strides=2, activation='relu', padding='same')(x)
    x = layers.Flatten()(x)
    latent = layers.Dense(latent_dim, name="latent_code")(x)
    encoder = models.Model(encoder_input, latent, name="encoder")

    # Decoder
    decoder_input = layers.Input(shape=(latent_dim,), name="dec_in")
    x = layers.Dense(16*16*64, activation='relu')(decoder_input)
    x = layers.Reshape((16,16,64))(x)
    x = layers.Conv2DTranspose(64, 3, strides=2, activation='relu', padding='same')(x)
    x = layers.Conv2DTranspose(32, 3, strides=2, activation='relu', padding='same')(x)
    decoder_output = layers.Conv2DTranspose(1, 3, activation='sigmoid', padding='same', name="dec_out")(x)
    decoder = models.Model(decoder_input, decoder_output, name="decoder")

    # Full AE
    ae_output = decoder(encoder(encoder_input))
    autoencoder = models.Model(encoder_input, ae_output, name="autoencoder")
    return autoencoder, encoder, decoder