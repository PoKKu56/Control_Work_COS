from models.image_filter import ImageFilter
import numpy as np

class EdgeDetectionFilters(ImageFilter):
    """Класс для детектирования границ"""
    
    def sobel_filter(self):
        """Оператор Собеля для горизонтальных и вертикальных границ"""
        sobel_x = [[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]]
        
        sobel_y = [[-1, -2, -1],
                   [0, 0, 0],
                   [1, 2, 1]]
        
        grad_x = self.apply_convolution(sobel_x)
        grad_y = self.apply_convolution(sobel_y)
        
        # Вычисление градиента
        gradient = np.sqrt(grad_x**2 + grad_y**2)
        direction = np.arctan2(grad_y, grad_x)
        
        return gradient, direction
    
    def canny_edge_detector(self, low_threshold=50, high_threshold=150):
        """Полная реализация алгоритма Кэнни"""
        # 1. Гауссовское размытие
        gaussian_kernel = np.array([
            [2, 4, 5, 4, 2],
            [4, 9, 12, 9, 4],
            [5, 12, 15, 12, 5],
            [4, 9, 12, 9, 4],
            [2, 4, 5, 4, 2]
        ], dtype=np.float32)

        gaussian_kernel /= gaussian_kernel.sum()

        blurred = self.apply_convolution(gaussian_kernel)

        # 2. Вычисление градиентов (Собель)

        sobel_x = np.array([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ])

        sobel_y = np.array([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1]
        ])

        original_image = self.image.copy()

        self.image = blurred

        grad_x = self.apply_convolution(sobel_x)
        grad_y = self.apply_convolution(sobel_y)

        self.image = original_image

        gradient = np.sqrt(grad_x**2 + grad_y**2)
        gradient = gradient / gradient.max() * 255

        direction = np.arctan2(grad_y, grad_x)

        angle = direction * 180. / np.pi
        angle[angle < 0] += 180

        # 3. Подавление немаксимумов

        height, width = gradient.shape

        nms = np.zeros((height, width), dtype=np.float32)

        for i in range(1, height - 1):
            for j in range(1, width - 1):

                q = 255
                r = 255

                current_angle = angle[i, j]

                if (0 <= current_angle < 22.5) or (157.5 <= current_angle <= 180):
                    q = gradient[i, j + 1]
                    r = gradient[i, j - 1]

                elif 22.5 <= current_angle < 67.5:
                    q = gradient[i + 1, j - 1]
                    r = gradient[i - 1, j + 1]

                elif 67.5 <= current_angle < 112.5:
                    q = gradient[i + 1, j]
                    r = gradient[i - 1, j]

                elif 112.5 <= current_angle < 157.5:
                    q = gradient[i - 1, j - 1]
                    r = gradient[i + 1, j + 1]

                if gradient[i, j] >= q and gradient[i, j] >= r:
                    nms[i, j] = gradient[i, j]
                else:
                    nms[i, j] = 0

        # 4. Двойная пороговая фильтрация

        strong = 255
        weak = 75

        result = np.zeros((height, width), dtype=np.uint8)

        strong_i, strong_j = np.where(nms >= high_threshold)
        weak_i, weak_j = np.where(
            (nms >= low_threshold) &
            (nms < high_threshold)
        )

        result[strong_i, strong_j] = strong
        result[weak_i, weak_j] = weak

        # 5. Трассировка границ гистерезисом

        for i in range(1, height - 1):
            for j in range(1, width - 1):

                if result[i, j] == weak:

                    if (
                        (result[i + 1, j - 1] == strong) or
                        (result[i + 1, j] == strong) or
                        (result[i + 1, j + 1] == strong) or
                        (result[i, j - 1] == strong) or
                        (result[i, j + 1] == strong) or
                        (result[i - 1, j - 1] == strong) or
                        (result[i - 1, j] == strong) or
                        (result[i - 1, j + 1] == strong)
                    ):
                        result[i, j] = strong
                    else:
                        result[i, j] = 0

        return result
        
