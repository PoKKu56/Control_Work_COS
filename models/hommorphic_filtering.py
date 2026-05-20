import numpy as np

class HomomorphicFiltering:
    """
    Гомоморфная фильтрация для раздельной обработки
    освещенности и отражательной способности
    """
    def apply_homomorphic_filter(self, image, gamma_low=0.5, gamma_high=2.0, 
                                 c=1, d0=50):
        """
        Гомоморфная фильтрация
        Steps:
        1. ln(1 + image)
        2. DFT
        3. Применение фильтра высоких частот
        4. IDFT
        5. exp(result)
        Filter: H(u,v) = (γH - γL)[1 - exp(-c*D²(u,v)/d0²)] + γL
        """
        # 1. Логарифмическое преобразование
        img_log = np.log1p(image.astype(float))
        # 2. Преобразование Фурье
        img_fft = np.fft.fft2(img_log)
        img_fft_shift = np.fft.fftshift(img_fft)
        # 3. Создание гомоморфного фильтра
        rows, cols = image.shape
        crow, ccol = rows // 2, cols // 2
        # Матрица расстояний
        u = np.arange(cols) - ccol
        v = np.arange(rows) - crow
        U, V = np.meshgrid(u, v)
        D = np.sqrt(U**2 + V**2)
        # Формула фильтра
        H = (gamma_high - gamma_low) * (1 - np.exp(-c * (D**2) / (d0**2))) + gamma_low
        # 4. Применение фильтра
        filtered = img_fft_shift * H
        # 5. Обратное преобразование
        img_filtered = np.fft.ifft2(np.fft.ifftshift(filtered))
        img_exp = np.exp(np.real(img_filtered)) - 1
        return np.clip(img_exp, 0, 1), H
