import numpy as np
import matplotlib.pyplot as plt
from models.frequency_domain_filters import FrequencyDomainFilters

def create_ideal_highpass(shape, cutoff):
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2

    mask = np.ones((rows, cols))

    u, v = np.meshgrid(
        np.arange(cols) - ccol,
        np.arange(rows) - crow
    )

    D = np.sqrt(u**2 + v**2)

    mask[D <= cutoff] = 0

    return mask

def create_gaussian_lowpass(shape, sigma):
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2

    u, v = np.meshgrid(
        np.arange(cols) - ccol,
        np.arange(rows) - crow
    )

    D = np.sqrt(u**2 + v**2)

    mask = np.exp(-(D**2) / (2 * sigma**2))

    return mask

size = 256

x = np.linspace(0, 1, size)
y = np.linspace(0, 1, size)

X, Y = np.meshgrid(x, y)

low_freq = np.sin(2 * np.pi * 5 * X)

mid_freq = np.sin(2 * np.pi * 20 * X)

high_freq = np.sin(2 * np.pi * 50 * X)

image = low_freq + 0.5 * mid_freq + 0.2 * high_freq

image = (image - image.min()) / (image.max() - image.min()) * 255

image = image.astype(np.uint8)

plt.imshow(image, cmap='gray')
plt.title("Тестовое изображение")
plt.show()

fdf = FrequencyDomainFilters()

ideal_lpf = fdf.create_ideal_lowpass(image.shape, cutoff=20)

ideal_hpf = create_ideal_highpass(image.shape, cutoff=20)

gaussian_lpf = create_gaussian_lowpass(image.shape, sigma=20)

gaussian_hpf = fdf.create_gaussian_highpass(image.shape, sigma=20)

butterworth = fdf.create_butterworth_bandpass(
    image.shape,
    low_cut=10,
    high_cut=40,
    order=2
)

img_lpf, _ = fdf.apply_frequency_filter(image, ideal_lpf)
img_hpf, _ = fdf.apply_frequency_filter(image, ideal_hpf)

img_glpf, _ = fdf.apply_frequency_filter(image, gaussian_lpf)
img_ghpf, _ = fdf.apply_frequency_filter(image, gaussian_hpf)

img_butter, _ = fdf.apply_frequency_filter(image, butterworth)


fig, axes = plt.subplots(2, 3, figsize=(15, 10))

axes[0, 0].imshow(image, cmap='gray')
axes[0, 0].set_title("Оригинал")

axes[0, 1].imshow(img_lpf, cmap='gray')
axes[0, 1].set_title("Низкие частоты")

axes[0, 2].imshow(img_hpf, cmap='gray')
axes[0, 2].set_title("Высокие частоты")

axes[1, 0].imshow(img_glpf, cmap='gray')
axes[1, 0].set_title("Плавное размытие")

axes[1, 1].imshow(img_ghpf, cmap='gray')
axes[1, 1].set_title("Выделение контуров")

axes[1, 2].imshow(img_butter, cmap='gray')
axes[1, 2].set_title("Пропуск определенного диапазона частот")

plt.show()