import tensorflow as tf

def load_mnist(batch_size=64):
    (x_train, _), (_, _) = tf.keras.datasets.mnist.load_data()

    x_train = x_train.astype("float32")
    x_train = (x_train / 127.5) - 1.0
    x_train = x_train.reshape(-1, 28, 28, 1)

    dataset = tf.data.Dataset.from_tensor_slices(x_train)
    dataset = dataset.shuffle(60000).batch(batch_size)

    return dataset
