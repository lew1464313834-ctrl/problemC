
import time

import cv2
import numpy as np
from PIL import Image

from unet import Unet

if __name__ == "__main__":
    count           = False
    name_classes    = ["background","1"]
    video_path      = 0
    video_save_path = ""
    video_fps       = 25.0

    test_interval = 100

    simplify        = True
    unet = Unet()
    img = r'datasets\JPEGImages\2_v000.jpg'
    
    image = Image.open(img)
    r_image = unet.detect_image(image, count=count, name_classes=name_classes)
    r_image.show()

    