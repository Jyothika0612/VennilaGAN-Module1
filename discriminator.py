from tensorflow.keras import layers, models


def build_discriminator():
    model = models.Sequential()

    model.add(layers.Input(shape=(28, 28, 1)))
    model.add(layers.Conv2D(64, 3, strides=2, padding='same'))
    model.add(layers.LeakyReLU(0.2))

    model.add(layers.Conv2D(128, 3, strides=2, padding='same'))
    model.add(layers.LeakyReLU(0.2))

    model.add(layers.Flatten())
    model.add(layers.Dense(1, activation='sigmoid'))

    return model
