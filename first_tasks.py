from models.blur_filters import BlurFilters
from models.edge_detection_filters import EdgeDetectionFilters
from models.fourier_transformer import FourierTransformer
from models.image_filter import ImageFilter


import time
import matplotlib.pyplot as plt


# Загрузка изображения
img_filter = ImageFilter("test.png")
image = img_filter.image

ft = FourierTransformer()  

# ---------------- DFT ----------------

start = time.time()

dft_result = ft.dft_2d(image)

dft_time = time.time() - start

print(f"DFT time: {dft_time:.3f} sec")

# ---------------- FFT ----------------

start = time.time()

fft_result = ft.fft_2d(image)

fft_time = time.time() - start

print(f"FFT time: {fft_time:.6f} sec")

magnitude, phase = ft.visualize_spectrum(fft_result)

plt.figure(figsize=(12, 5))

# Амплитудный спектр
plt.subplot(1, 2, 1)
plt.imshow(magnitude, cmap='gray')
plt.title("Magnitude Spectrum")

# Фазовый спектр
plt.subplot(1, 2, 2)
plt.imshow(phase, cmap='gray')
plt.title("Phase Spectrum")

plt.show()