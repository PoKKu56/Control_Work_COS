from models.blur_filters import BlurFilters
from models.frequency_domain_filters import FrequencyDomainFilters
import numpy as np
import time


class FilterAnalysis:
    """Сравнительный анализ методов фильтрации"""
    
    def compare_spatial_frequency(self, image, kernel_size=15):
        start = time.time()

        spatial_filter = BlurFilters(image.copy())
        spatial_result = spatial_filter.gaussian_blur(
            sigma=kernel_size / 6,
            kernel_size=kernel_size
        )

        spatial_time = time.time() - start

        start = time.time()

        freq_filter = FrequencyDomainFilters()

        mask = freq_filter.create_gaussian_highpass(
            image.shape,
            sigma=kernel_size / 6
        )

        freq_result, spectrum = freq_filter.apply_frequency_filter(
            image,
            mask
        )

        freq_time = time.time() - start

        mse = np.mean((image - spatial_result) ** 2)
        psnr_spatial = 10 * np.log10(1 / mse) if mse != 0 else float('inf')

        mse = np.mean((image - freq_result) ** 2)
        psnr_freq = 10 * np.log10(1 / mse) if mse != 0 else float('inf')

        return {
            "spatial_time": spatial_time,
            "frequency_time": freq_time,
            "psnr_spatial": psnr_spatial,
            "psnr_frequency": psnr_freq,
            "spatial_result": spatial_result,
            "frequency_result": freq_result
        }
    
    def pad_kernel(self, kernel, target_size=256):
        kernel = np.array(kernel)
        padded = np.zeros((target_size, target_size))

        kh, kw = kernel.shape
        padded[:kh, :kw] = kernel

        return padded
    
    def analyze_frequency_response(self, spatial_kernel):
        """
        Анализ частотной характеристики пространственного фильтра
        
        H(u,v) = DFT{h(x,y)}
        """
        # Вычислить DFT ядра
        kernel_padded = self.pad_kernel(spatial_kernel, target_size=256)

        freq_response = np.fft.fft2(kernel_padded)
        freq_response_shifted = np.fft.fftshift(freq_response)

        magnitude = np.abs(freq_response_shifted)
        phase = np.angle(freq_response_shifted)

        return magnitude, phase
    
    def optimal_filter_selection(self, image, noise_type):
        """
        Выбор оптимального метода фильтрации по типу шума
        """
        noise_analysis = {
            'gaussian': {
                'spatial': 'gaussian_blur',
                'frequency': 'gaussian_lpf',
                'params': {'sigma': 1.5}
            },
            'periodic': {
                'spatial': 'not recommended',
                'frequency': 'notch_filter',
                'params': {'radius': 5}
            },
            'salt_pepper': {
                'spatial': 'median_filter',
                'frequency': 'not recommended',
                'params': {'size': 3}
            },
            'speckle': {
                'spatial': 'bilateral_filter',
                'frequency': 'homomorphic_filter',
                'params': {'sigma_color': 0.1, 'sigma_space': 10}
            }
        }

        return noise_analysis.get(noise_type, {
            "error": "unknown noise type"
        })
