from models.hommorphic_filtering import HomomorphicFiltering
from PIL import Image
from skimage import exposure
import numpy as np
import matplotlib.pyplot as plt

image = Image.open("test.png").convert("L")

image = image.resize((256, 256))

image = np.array(image, dtype=np.float32) / 255.0

hf = HomomorphicFiltering()

filtered_image, H = hf.apply_homomorphic_filter(
    image,
    gamma_low=0.5,
    gamma_high=2.0,
    c=1,
    d0=50
)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(image, cmap='gray')
plt.title("Оригинальное изображение")

plt.subplot(1, 3, 2)
plt.imshow(filtered_image, cmap='gray')
plt.title("Гомоморфная фильтрация")

plt.subplot(1, 3, 3)
plt.imshow(H, cmap='gray')
plt.title("Фильтр H(u,v)")

plt.show()

equalized = exposure.equalize_hist(image)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(filtered_image, cmap='gray')
plt.title("Homomorphic Filter")

plt.subplot(1, 2, 2)
plt.imshow(equalized, cmap='gray')
plt.title("Histogram Equalization")

plt.show()