import numpy as np
from PIL import Image

data = np.load("dataset/dermamnist_corrected_28.npz")

print("Available keys:", data.files)

images = data["test_images"]
labels = data["test_labels"]

Image.fromarray(images[0]).save("test_skin_image.png")

print("Image saved: test_skin_image.png")
print("Actual label:", labels[0])