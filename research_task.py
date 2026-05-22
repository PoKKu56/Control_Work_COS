import numpy as np
from models.hybrid_image_filter import HybridImageFilter
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

image = Image.open("test.png").convert("L")

image = image.resize((256, 256))

image = np.array(image, dtype=np.float32) / 255.0

hybrid = HybridImageFilter()

hybrid_result = hybrid.adaptive_hybrid_filter(image)

spectrum = np.fft.fft2(image)

energy_low, energy_mid, energy_high = (
    hybrid.analyze_energy_bands(spectrum)
)

print("Low:", energy_low)
print("Mid:", energy_mid)
print("High:", energy_high)

fusion_result = hybrid.wavelet_fourier_fusion(image)

gaussian_result = hybrid.gaussian_filter(image, sigma=2)

frequency_result = hybrid.frequency_lowpass(
    image,
    cutoff_ratio=0.2
)

plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
plt.imshow(gaussian_result, cmap='gray')
plt.title("Gaussian Filter")

plt.subplot(2, 2, 2)
plt.imshow(frequency_result, cmap='gray')
plt.title("Frequency Filter")

plt.subplot(2, 2, 3)
plt.imshow(hybrid_result, cmap='gray')
plt.title("Adaptive Hybrid Filter")

plt.subplot(2, 2, 4)
plt.imshow(fusion_result, cmap='gray')
plt.title("Wavelet Fourier Fusion")

plt.show()