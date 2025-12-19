from tensorflow.keras import layers, models


def build_generator():
    model = models.Sequential()

    model.add(layers.Input(shape=(100,)))
    model.add(layers.Dense(7 * 7 * 256))
    model.add(layers.Reshape((7, 7, 256)))

    model.add(layers.Conv2DTranspose(128, 4, strides=2, padding='same'))
    model.add(layers.ReLU())

    model.add(layers.Conv2DTranspose(64, 4, strides=2, padding='same'))
    model.add(layers.ReLU())

    model.add(layers.Conv2D(1, 7, padding='same', activation='tanh'))

    return model


from tensorflow.keras import layers, models


def build_generator():
    model = models.Sequential()

    model.add(layers.Input(shape=(100,)))
    model.add(layers.Dense(7 * 7 * 256))
    model.add(layers.Reshape((7, 7, 256)))

    model.add(layers.Conv2DTranspose(128, 4, strides=2, padding='same'))
    model.add(layers.ReLU())

    model.add(layers.Conv2DTranspose(64, 4, strides=2, padding='same'))
    model.add(layers.ReLU())

    model.add(layers.Conv2D(1, 7, padding='same', activation='tanh'))

    return model
