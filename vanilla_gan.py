from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input
from generator import build_generator
from discriminator import build_discriminator

def build_gan():
    generator = build_generator()
    discriminator = build_discriminator()

    discriminator.compile(
        loss='binary_crossentropy',
        optimizer=Adam(0.0002, 0.5),
        metrics=['accuracy']
    )

    discriminator.trainable = False

    gan_input = Input(shape=(100,))
    fake_image = generator(gan_input)
    gan_output = discriminator(fake_image)

    gan = Model(gan_input, gan_output)
    gan.compile(loss='binary_crossentropy', optimizer=Adam(0.0002, 0.5))

    return generator, discriminator, gan
