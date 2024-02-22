import cv2 as cv
import numpy as np
import random

img_size = 256
# Create a blank 256x256 image
image = 255 * np.ones((img_size, img_size, 3), dtype=np.uint8)

BAR_LEN = 16
DET_BAR_LEN = True
THICKNESS = 2
DET_THICKNESS = True
DET_OFFSET = False
MULTI = True
num_bars = 6

def bar_len():
    if DET_BAR_LEN: return BAR_LEN
    else: return np.random.randint(BAR_LEN//2, BAR_LEN)

def thickness():
    if DET_THICKNESS: return THICKNESS
    else: return random.randint(1, THICKNESS)

def offset(off):
    if DET_OFFSET: return off
    else: return np.random.randint(-off, off)


# Define the number of bars and their width
# Calculate the spacing between the bars
spacing = img_size // num_bars

theta_regular = np.pi/2
theta_salient = np.pi/4

salient_bar_pos = [(i, j) for i in range(4,num_bars) for j in range(num_bars)] if MULTI else [(2, 4),]

# Draw the vertical bars
for i in range(num_bars):
    for j in range(num_bars):
        off_x = offset(3)
        off_y = offset(3)
        xc, yc = i * spacing + spacing//2 + off_x, j * spacing + spacing//2 + off_y

        th = theta_regular if (i, j) not in salient_bar_pos else theta_salient
        _bl = bar_len()

        xy1 = (int(xc + np.cos(th) * _bl//2), int(yc + np.sin(th) * _bl//2))
        xy2 = (int(xc - np.cos(th) * _bl//2), int(yc - np.sin(th) * _bl//2))

        _tck = thickness()
        cv.line(image, np.asarray(xy1), np.asarray(xy2), (0, 0, 0), thickness=_tck)

# Display the image
cv.imshow("Image", image)
cv.waitKey(1000)
cv.destroyAllWindows()
#cv.imwrite(f"lines_{str.replace(f'{theta_salient/np.pi:.2f}', '.', '-')}pi.png", image)
cv.imwrite(f"lines_" + 
           f"{'multi_' if MULTI else ''}"           + 
           f"{'dl' if DET_BAR_LEN else 'rl'}_"      +
           f"{'dt' if DET_THICKNESS else 'rt'}_"    + 
           f"{'do' if DET_OFFSET else 'ro'}_"       + 
           f"{str.replace(f'{theta_salient/np.pi:.2f}', '.', '-')}pi.png", image)