import numpy as np

import cv2 as cv


cv.imshow("test", np.zeros((100, 100, 3)))
cv.waitKey(0)
cv.destroyAllWindows()