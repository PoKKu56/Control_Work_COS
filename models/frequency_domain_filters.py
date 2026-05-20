import numpy as np

class FrequencyDomainFilters:
    """Фильтрация в частотной области"""
    
    def create_ideal_lowpass(self, shape, cutoff):
        """
        Идеальный фильтр низких частот
        
        Parameters:
            shape: размеры изображения (rows, cols)
            cutoff: радиус отсечки (в пикселях)
        """
        rows, cols = shape
        crow, ccol = rows // 2, cols // 2
        
        mask = np.zeros((rows, cols))
        # Создать круговую маску с радиусом cutoff
        u, v = np.meshgrid(
            np.arange(cols) - ccol,
            np.arange(rows) - crow
        )

        D = np.sqrt(u**2 + v**2)

        mask[D <= cutoff] = 1
        
        return mask
    
    def create_gaussian_highpass(self, shape, sigma):
        """
        Гауссовский фильтр высоких частот
        
        H(u,v) = 1 - exp(-D²(u,v)/(2σ²))
        """
        rows, cols = shape
        crow, ccol = rows // 2, cols // 2
        
        # Создать матрицу расстояний от центра
        u, v = np.meshgrid(np.arange(cols) - ccol, np.arange(rows) - crow)
        D = np.sqrt(u**2 + v**2)
        
        # Реализовать формулу гауссовского HPF
        mask = 1 - np.exp(-(D**2) / (2 * sigma**2))
        
        return mask
    
    def create_butterworth_bandpass(self, shape, low_cut, high_cut, order=2):
        """
        Полосовой фильтр Баттерворта
        
        Parameters:
            low_cut: нижняя частота среза
            high_cut: верхняя частота среза
            order: порядок фильтра
        """
        # Реализовать формулу фильтра Баттерворта
        # H(u,v) = 1 / (1 + (D(u,v)/low_cut)^(2n)) * 
        #          1 / (1 + (high_cut/D(u,v))^(2n))
        rows, cols = shape
        crow, ccol = rows // 2, cols // 2

        u, v = np.meshgrid(
            np.arange(cols) - ccol,
            np.arange(rows) - crow
        )

        D = np.sqrt(u**2 + v**2)

        # защита от деления на 0
        D[D == 0] = 1e-6

        low_pass = 1 / (1 + (D / high_cut)**(2 * order))
        high_pass = 1 / (1 + (low_cut / D)**(2 * order))

        mask = low_pass * high_pass

        return mask
    
    def apply_frequency_filter(self, image, filter_mask):
        """
        Применение фильтра в частотной области
        
        Steps:
        1. Преобразование Фурье изображения
        2. Сдвиг нулевой частоты
        3. Поэлементное умножение на маску фильтра
        4. Обратный сдвиг
        5. Обратное преобразование Фурье
        """
        # 1. Прямое преобразование Фурье
        f = np.fft.fft2(image)
        fshift = np.fft.fftshift(f)
        
        # 2. Применение фильтра
        filtered = fshift * filter_mask
        
        # 3. Обратное преобразование
        f_ishift = np.fft.ifftshift(filtered)
        img_back = np.fft.ifft2(f_ishift)
        img_back = np.abs(img_back)
        
        return img_back, np.log1p(np.abs(filtered))
