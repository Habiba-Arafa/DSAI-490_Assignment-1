import tensorflow as tf
from tensorflow.keras import layers, models

class ReparameterisedSampling(layers.Layer):
    def call(self, inputs):
        mean, log_var = inputs
        batch = tf.shape(mean)[0]
        dim = tf.shape(mean)[1]
        epsilon = tf.random.normal(shape=(batch, dim))
        return mean + tf.exp(0.5 * log_var) * epsilon

def build_variational_ae(input_shape=(64,64,1), latent_dim=32):
    # Encoder
    enc_in = layers.Input(shape=input_shape, name="vae_enc_in")
    x = layers.Conv2D(32, 3, strides=2, activation='relu', padding='same')(enc_in)
    x = layers.Conv2D(64, 3, strides=2, activation='relu', padding='same')(x)
    x = layers.Flatten()(x)
    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
    z = ReparameterisedSampling()([z_mean, z_log_var])
    encoder = models.Model(enc_in, [z_mean, z_log_var, z], name="vae_encoder")

    # Decoder
    dec_in = layers.Input(shape=(latent_dim,), name="vae_dec_in")
    x = layers.Dense(16*16*64, activation='relu')(dec_in)
    x = layers.Reshape((16,16,64))(x)
    x = layers.Conv2DTranspose(64, 3, strides=2, activation='relu', padding='same')(x)
    x = layers.Conv2DTranspose(32, 3, strides=2, activation='relu', padding='same')(x)
    dec_out = layers.Conv2DTranspose(1, 3, activation='sigmoid', padding='same', name="vae_dec_out")(x)
    decoder = models.Model(dec_in, dec_out, name="vae_decoder")

    # VAE model with loss tracking
    class VAE(tf.keras.Model):
        def __init__(self, encoder, decoder, **kwargs):
            super().__init__(**kwargs)
            self.encoder = encoder
            self.decoder = decoder
            self.total_loss_tracker = tf.keras.metrics.Mean(name="total_loss")
            self.recon_loss_tracker = tf.keras.metrics.Mean(name="reconstruction_loss")
            self.kl_loss_tracker = tf.keras.metrics.Mean(name="kl_loss")

        @property
        def metrics(self):
            return [self.total_loss_tracker, self.recon_loss_tracker, self.kl_loss_tracker]

        def call(self, inputs):
            _, _, z = self.encoder(inputs)
            return self.decoder(z)

        def train_step(self, data):
            x, _ = data
            with tf.GradientTape() as tape:
                z_mean, z_log_var, z = self.encoder(x)
                reconstruction = self.decoder(z)
                recon_loss = tf.reduce_mean(
                    tf.reduce_sum(tf.keras.losses.binary_crossentropy(x, reconstruction), axis=(1,2))
                )
                kl_loss = -0.5 * tf.reduce_mean(
                    tf.reduce_sum(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1)
                )
                total_loss = recon_loss + kl_loss
            grads = tape.gradient(total_loss, self.trainable_weights)
            self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
            self.total_loss_tracker.update_state(total_loss)
            self.recon_loss_tracker.update_state(recon_loss)
            self.kl_loss_tracker.update_state(kl_loss)
            return {
                "loss": self.total_loss_tracker.result(),
                "reconstruction_loss": self.recon_loss_tracker.result(),
                "kl_loss": self.kl_loss_tracker.result()
            }

    vae_model = VAE(encoder, decoder)
    return vae_model, encoder, decoder