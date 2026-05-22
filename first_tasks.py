import time
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from models.fourier_transformer import FourierTransformer

image = Image.open("test.png").convert("L")

image_array = np.array(image, dtype=np.float32)

ft = FourierTransformer()

start_dft = time.time()

dft_result = ft.dft_2d(image_array)

end_dft = time.time()

dft_time = end_dft - start_dft

start_fft = time.time()

fft_result = ft.fft_2d(image_array)

end_fft = time.time()

fft_time = end_fft - start_fft

print(f"Время DFT: {dft_time:.4f} секунд")
print(f"Время FFT: {fft_time:.4f} секунд")

print(f"FFT быстрее DFT примерно в {dft_time / fft_time:.2f} раз")

fft_result = ft.fft_2d(image_array)

magnitude, phase = ft.visualize_spectrum(fft_result)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(magnitude, cmap='gray')
plt.title("Амплитудный спектр")

plt.subplot(1, 2, 2)
plt.imshow(phase, cmap='gray')
plt.title("Фазовый спектр")

plt.show()