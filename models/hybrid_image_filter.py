import numpy as np
import pywt

class HybridImageFilter:
    """
    Гибридная фильтрация:
    - частотная обработка (FFT)
    - пространственная обработка
    - wavelet fusion
    """

    def analyze_energy_bands(self, spectrum):
        """
        Делит спектр на низкие / средние / высокие частоты
        """

        magnitude = np.abs(np.fft.fftshift(spectrum))

        h, w = magnitude.shape
        cy, cx = h // 2, w // 2

        y, x = np.ogrid[:h, :w]
        dist = np.sqrt((x - cx)**2 + (y - cy)**2)

        max_d = np.max(dist) + 1e-8

        low_mask = dist < 0.2 * max_d
        mid_mask = (dist >= 0.2 * max_d) & (dist < 0.6 * max_d)
        high_mask = dist >= 0.6 * max_d

        total = np.sum(magnitude) + 1e-8

        energy_low = np.sum(magnitude * low_mask) / total
        energy_mid = np.sum(magnitude * mid_mask) / total
        energy_high = np.sum(magnitude * high_mask) / total

        return energy_low, energy_mid, energy_high


    def gaussian_filter(self, image, sigma=1):
        """
        Простое гауссово размытие (без scipy)
        """
        size = int(6 * sigma + 1)
        if size % 2 == 0:
            size += 1

        ax = np.linspace(-(size // 2), size // 2, size)
        xx, yy = np.meshgrid(ax, ax)

        kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
        kernel /= np.sum(kernel)

        return self.convolve(image, kernel)

    def convolve(self, image, kernel):
        """
        Простая свёртка
        """
        h, w = image.shape
        kh, kw = kernel.shape

        pad_h, pad_w = kh // 2, kw // 2

        padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='reflect')

        result = np.zeros_like(image, dtype=np.float32)

        for i in range(h):
            for j in range(w):
                region = padded[i:i+kh, j:j+kw]
                result[i, j] = np.sum(region * kernel)

        return result

    def frequency_lowpass(self, image, cutoff_ratio=0.2):

        f = np.fft.fft2(image)
        fshift = np.fft.fftshift(f)

        h, w = image.shape
        cy, cx = h // 2, w // 2

        y, x = np.ogrid[:h, :w]
        dist = np.sqrt((x - cx)**2 + (y - cy)**2)

        mask = dist < cutoff_ratio * np.max(dist)

        filtered = fshift * mask

        result = np.fft.ifft2(np.fft.ifftshift(filtered))
        return np.real(result)

    def adaptive_hybrid_filter(self, image):

        spectrum = np.fft.fft2(image)

        energy_low, energy_mid, energy_high = self.analyze_energy_bands(spectrum)

        threshold = 0.25

        # high-frequency handling
        if energy_high > threshold:
            high_component = self.gaussian_filter(image, sigma=1)
        else:
            high_component = self.gaussian_filter(image, sigma=2)

        # low-frequency structure
        low_component = self.frequency_lowpass(image)

        # adaptive fusion
        result = (
            0.6 * low_component +
            0.4 * high_component
        )

        return np.clip(result, 0, 1)

    def wavelet_fourier_fusion(self, image):

        coeffs = pywt.wavedec2(image, 'db4', level=2)

        # low-frequency part (approximation)
        approx = coeffs[0]
        approx_filtered = self.frequency_lowpass(approx, cutoff_ratio=0.3)

        new_coeffs = [approx_filtered]

        # detail coefficients
        for detail in coeffs[1:]:
            cH, cV, cD = detail

            cH = self.gaussian_filter(cH, sigma=0.8)
            cV = self.gaussian_filter(cV, sigma=0.8)
            cD = self.gaussian_filter(cD, sigma=0.8)

            new_coeffs.append((cH, cV, cD))

        reconstructed = pywt.waverec2(new_coeffs, 'db4')

        return np.clip(reconstructed, 0, 1)