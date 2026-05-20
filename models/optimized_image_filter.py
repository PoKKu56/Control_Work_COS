from models.image_filter import ImageFilter

import numpy as np

class OptimizedImageFilter(ImageFilter):
    """Оптимизированная версия с использованием техник ускорения"""
    
    def apply_convolution_fft(self, kernel):
        """Свертка через быстрое преобразование Фурье"""
        # Реализовать свертку в частотной области
        image = self.image
        kernel = np.array(kernel)

        h, w = image.shape
        kh, kw = kernel.shape

        new_h = h + kh - 1
        new_w = w + kw - 1

        fft_image = np.fft.fft2(image, s=(new_h, new_w))
        fft_kernel = np.fft.fft2(kernel, s=(new_h, new_w))

        result_fft = fft_image * fft_kernel

        result = np.fft.ifft2(result_fft)

        result = np.real(result)

        return result[:h, :w]

    def apply_separable_convolution(self, kernel_row, kernel_col):
        """
        Разделяемая свертка для ускорения вычислений
        Если ядро можно представить как outer product
        """
        image = self.image

        temp = self._convolve_1d(image, kernel_row, axis=1)

        result = self._convolve_1d(temp, kernel_col, axis=0)

        return result
