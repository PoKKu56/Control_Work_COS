import numpy as np
import matplotlib.pyplot as plt

class PeriodicNoiseRemoval:
    """Удаление периодических помех в частотной области"""
    
    def add_periodic_noise(self, image, frequency, amplitude=0.5):
        """
        Добавление синусоидального шума
        
        Parameters:
            frequency: частота шума (в пикселях)
            amplitude: амплитуда шума
        """
        rows, cols = image.shape
        x = np.arange(cols)
        y = np.arange(rows)
        X, Y = np.meshgrid(x, y)
        
        # Создать синусоидальный шум
        noise = amplitude * np.sin(2 * np.pi * frequency * X / cols + 
                                   2 * np.pi * frequency * Y / rows)
        
        noisy_image = image + noise
        return np.clip(noisy_image, 0, 1)
    
    def notch_filter(self, shape, notch_centers, radius=5):
        """
        Режекторный фильтр для удаления периодического шума
        
        Parameters:
            shape: размер изображения
            notch_centers: список центров режекторных фильтров [(u1,v1), (u2,v2)]
            radius: радиус режекторного фильтра
        """
        rows, cols = shape
        mask = np.ones((rows, cols))
        center_row, center_col = rows // 2, cols // 2
        
        for u, v in notch_centers:
            # Преобразование координат в систему с центром в (0,0)
            u_centered = u - center_col
            v_centered = v - center_row
            
            # Создать круговую область с нулями
            y, x = np.ogrid[:rows, :cols]
            dist_from_center = np.sqrt((x - u)**2 + (y - v)**2)
            mask[dist_from_center <= radius] = 0
            
            # Также заблокировать симметричную точку
            u_sym = center_col - u_centered
            v_sym = center_row - v_centered
            dist_sym = np.sqrt((x - u_sym)**2 + (y - v_sym)**2)
            mask[dist_sym <= radius] = 0
        
        return mask
    
    def interactive_notch_filtering(self, image):
        """
        Интерактивный выбор точек для режекторной фильтрации
        """
        # 1. Вычислить и отобразить спектр
        # 2. Позволить пользователю кликать по пикам шума
        # 3. Применить режекторный фильтр
        # 4. Показать результат
        f = np.fft.fft2(image)
        fshift = np.fft.fftshift(f)

        magnitude = np.log1p(np.abs(fshift))

        fig, ax = plt.subplots()
        ax.imshow(magnitude, cmap='gray')
        ax.set_title("Click noise peaks (close window when done)")

        points = plt.ginput(n=-1, timeout=0)  # бесконечный ввод кликов
        plt.close()

        notch_centers = [(int(x), int(y)) for x, y in points]

        mask = self.notch_filter(image.shape, notch_centers, radius=5)

        filtered = self.apply_frequency_filter(image, mask)

        return filtered
