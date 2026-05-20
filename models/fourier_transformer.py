import numpy as np

class FourierTransformer:
    """Класс для работы с преобразованием Фурье"""
    
    def dft_2d(self, image):
        """
        Реализация прямого 2D DFT по определению (наивный метод)
        O(N²M²) сложность
        """
        M, N = image.shape
        output = np.zeros((M, N), dtype=complex)
        
        for u in range(M):
            for v in range(N):
                sum_val = 0
                for x in range(M):
                    for y in range(N):
                        # Реализовать формулу DFT
                        exponent = -2j * np.pi * (
                            (u * x / M) + (v * y / N)
                        )

                        sum_val += image[x, y] * np.exp(exponent)
                output[u, v] = sum_val
        return output
    
    def fft_2d(self, image):
        """
        Реализация быстрого преобразования Фурье с использованием
        разделимости 2D FFT
        """
        # Реализовать через применение 1D FFT к строкам, затем к столбцам
        row_fft = np.array([
            np.fft.fft(row)
            for row in image
        ])

        col_fft = np.array([
            np.fft.fft(col)
            for col in row_fft.T
        ]).T

        return col_fft
    
    def visualize_spectrum(self, f_transform):
        """
        Визуализация спектра Фурье
        """

        f_shifted = self.center_spectrum(f_transform)

        magnitude = np.abs(f_shifted)

        magnitude_log = np.log1p(magnitude)

        phase = np.angle(f_shifted)

        return magnitude_log, phase
    
    def center_spectrum(self, f_transform):
        """
        Центрирование спектра:
        перенос низких частот в центр изображения
        """
        return np.fft.fftshift(f_transform)
