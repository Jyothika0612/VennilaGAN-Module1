from mnist_data_loader import load_mnist
from vanilla_gan import build_gan

dataset = load_mnist()
generator, discriminator, gan = build_gan()

print("MNIST dataset loaded successfully")
generator.summary()
discriminator.summary()
