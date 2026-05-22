from models.filter_analysis import FilterAnalysis
from PIL import Image
from models.blur_filters import BlurFilters
import numpy as np
import matplotlib.pyplot as plt

image = Image.open("test.png").convert("L")

image = image.resize((256, 256))

image = np.array(image, dtype=np.float32) / 255.0

analysis = FilterAnalysis()

kernel_sizes = [3, 5, 9, 15, 25, 35]

spatial_times = []
frequency_times = []

for k in kernel_sizes:

    result = analysis.compare_spatial_frequency(
        image,
        kernel_size=k
    )

    spatial_times.append(result["spatial_time"])
    frequency_times.append(result["frequency_time"])

    print(f"Kernel Size: {k}")
    print(f"Spatial Time: {result['spatial_time']:.5f}")
    print(f"Frequency Time: {result['frequency_time']:.5f}")
    print()

plt.figure(figsize=(8, 5))

plt.plot(kernel_sizes, spatial_times, marker='o')
plt.plot(kernel_sizes, frequency_times, marker='o')

plt.xlabel("Размер ядра")
plt.ylabel("Время выполнения")

plt.legend([
    "Spatial Filtering",
    "Frequency Filtering"
])

plt.title("Сравнение времени фильтрации")

plt.grid()

plt.show()

blur = BlurFilters("test.png")

kernel = blur._create_gaussian_kernel(
    sigma=2,
    size=15
)

magnitude, phase = analysis.analyze_frequency_response(kernel)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(np.log1p(magnitude), cmap='gray')
plt.title("Амплитудная характеристика")

plt.subplot(1, 2, 2)
plt.imshow(phase, cmap='gray')
plt.title("Фазовая характеристика")

plt.show()

noise_types = [
    "gaussian",
    "periodic",
    "salt_pepper",
    "speckle"
]

for noise in noise_types:

    recommendation = analysis.optimal_filter_selection(
        image,
        noise
    )

    print(f"\nТип шума: {noise}")

    print("Пространственный метод:",
          recommendation["spatial"])

    print("Частотный метод:",
          recommendation["frequency"])

    print("Параметры:",
          recommendation["params"])