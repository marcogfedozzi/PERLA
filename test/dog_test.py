import numpy as np
import matplotlib.pyplot as plt
import cv2 as cv
from mpl_toolkits.mplot3d import Axes3D
# matplotlib plots of a Difference of Gaussian filter, sigma1 = 5, sigma2 = 10import matplotlib.pyplot as plt

def difference_of_gaussian(x, sigma1, sigma2, l):
    c1 = 1/np.sqrt(2 * np.pi * sigma1**2)
    c2 = 1/np.sqrt(2 * np.pi * sigma2**2)
    return c1*np.exp(-(x-l)**2 / (2 * sigma1**2)) - c2*np.exp(-(x-l)**2 / (2 * sigma2**2))

_s1 = 2
_s2 = 10
l = 10*_s2 +1
x = np.linspace(0, l, l)
y = difference_of_gaussian(x, _s1, _s2, l/2)



plt.plot(x, y)
plt.xlabel('x')
plt.ylabel('Difference of Gaussian')
plt.title('Difference of Gaussian Filter')
plt.grid(True)

dog = cv.getGaussianKernel(ksize=l, sigma=_s1) - cv.getGaussianKernel(ksize=l, sigma=_s2)
plt.plot(dog)
plt.title('Difference of Gaussian Filter (openCV)')
plt.plot(cv.normalize(dog, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U))


_tmp = np.zeros((l, l))
_tmp[l//2,l//2] = 1

pos = cv.sepFilter2D(_tmp, -1, cv.getGaussianKernel(ksize=l, sigma=_s1), cv.getGaussianKernel(ksize=l, sigma=_s1))
neg = cv.sepFilter2D(_tmp, -1, cv.getGaussianKernel(ksize=l, sigma=_s2), cv.getGaussianKernel(ksize=l, sigma=_s2))

sombrero = pos - neg
sombrero = cv.normalize(sombrero, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U)

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

X, Y = np.meshgrid(x, x)
ax.plot_surface(X, Y, sombrero, cmap='hot')

# Use color to show height as a heatmap
cbar = plt.colorbar(ax.plot_surface(X, Y, sombrero, cmap='plasma'))
cbar.set_label('Height')

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('Sombrero Plot')

plt.show()