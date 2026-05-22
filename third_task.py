import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import gaussian_filter
from models.periodic_noise_removal import PeriodicNoiseRemoval

image = Image.open("test.png").convert("L")

image = image.resize((256, 256))

image = np.array(image, dtype=np.float32) / 255.0

pnr = PeriodicNoiseRemoval()

noisy_image = pnr.add_periodic_noise(
    image,
    frequency=20,
    amplitude=0.3
)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(image, cmap='gray')
plt.title("Оригинальное изображение")

plt.subplot(1, 2, 2)
plt.imshow(noisy_image, cmap='gray')
plt.title("Изображение с шумом")

plt.show()

f = np.fft.fft2(noisy_image)

fshift = np.fft.fftshift(f)

magnitude = np.log1p(np.abs(fshift))

plt.figure(figsize=(6, 6))

plt.imshow(magnitude, cmap='gray')
plt.title("Спектр изображения с шумом")

plt.show()

notch_centers = [
    (108, 128),
    (148, 128)
]

mask = pnr.notch_filter(
    noisy_image.shape,
    notch_centers,
    radius=5
)

fshift_filtered = fshift * mask

f_ishift = np.fft.ifftshift(fshift_filtered)

filtered_image = np.fft.ifft2(f_ishift)

filtered_image = np.abs(filtered_image)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(image, cmap='gray')
plt.title("Оригинал")

plt.subplot(1, 3, 2)
plt.imshow(noisy_image, cmap='gray')
plt.title("Изображение с шумом")

plt.subplot(1, 3, 3)
plt.imshow(filtered_image, cmap='gray')
plt.title("После notch-фильтра")

plt.show()

gaussian_result = gaussian_filter(noisy_image, sigma=2)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(filtered_image, cmap='gray')
plt.title("Notch Filter")

plt.subplot(1, 2, 2)
plt.imshow(gaussian_result, cmap='gray')
plt.title("Gaussian Blur")

plt.show()