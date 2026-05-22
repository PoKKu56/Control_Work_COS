from PIL import Image
import numpy as np

class ImageFilter:
    """Базовый класс для фильтрации изображений"""
    
    def __init__(self, image_path):
        self.image = self.load_image(image_path)
        self.height, self.width = len(self.image), len(self.image[0])
    
    def load_image(self, path):
        """Загрузка изображения в формате PGM/PPM или через Pillow"""
        #TODO Реализовать загрузку изображения
        if isinstance(path, np.ndarray):
            return path.astype(np.float32)

        image = Image.open(path).convert("L")
        return np.array(image, dtype=np.float32)
    
    def apply_convolution(self, kernel, padding='same'):
        """
        Применяет свертку с ядром kernel к изображению
        
        Args:
            kernel: ядро свертки (2D список/массив)
            padding: тип дополнения ('same', 'valid', 'zero')
        
        Returns:
            Отфильтрованное изображение
        """
        #TODO Реализовать свертку с разными типами padding
        kernel = np.array(kernel)
        kh, kw = kernel.shape

        pad_h = kh // 2
        pad_w = kw // 2

        if padding in ['same', 'zero']:
            padded = np.pad(
                self.image,
                ((pad_h, pad_h), (pad_w, pad_w)),
                mode='constant'
            )

        elif padding == 'valid':
            padded = self.image

        else:
            raise ValueError("Неверный тип padding")
        
        if padding == 'valid':
            out_h = self.height - kh + 1
            out_w = self.width - kw + 1
        else:
            out_h = self.height
            out_w = self.width

        result = np.zeros((out_h, out_w))

        for i in range(out_h):
            for j in range(out_w):

                region = padded[i:i + kh, j:j + kw]

                result[i, j] = np.sum(region * kernel)
        
        result = np.clip(result, 0, 255)

        return result.astype(np.uint8)
    
    def save_image(self, image_data, output_path):
        """Сохранение изображения"""
        
        image = Image.fromarray(image_data)
        image.save(output_path)
