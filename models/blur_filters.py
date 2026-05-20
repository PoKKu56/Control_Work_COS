from models.image_filter import ImageFilter
import numpy as np

class BlurFilters(ImageFilter):
    """Класс фильтров размытия"""
    
    def box_blur(self, kernel_size=3):
        """Усредняющий фильтр"""
        kernel = [[1/(kernel_size**2) for _ in range(kernel_size)] 
                 for _ in range(kernel_size)]
        return self.apply_convolution(kernel)
    
    def gaussian_blur(self, sigma=1.0, kernel_size=5):
        """Гауссовский фильтр"""
        # Сгенерировать ядро Гаусса
        kernel = self._create_gaussian_kernel(sigma, kernel_size)
        return self.apply_convolution(kernel)
    
    def _create_gaussian_kernel(self, sigma, size):
        """Создание гауссовского ядра"""
        kernel = np.zeros((size, size))
        center = size // 2
        
        for i in range(size):
            for j in range(size):
                x, y = i - center, j - center
                kernel[i, j] = np.exp(-(x**2 + y**2)/(2*sigma**2))
        
        kernel /= np.sum(kernel)  # Нормализация
        return kernel
