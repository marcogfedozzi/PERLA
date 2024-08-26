import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt

from mimoEnv.scene_composition.utils import DoubleCosine, InvDist


scale = np.pi #np.pi
c = 0.3 * scale
x = np.linspace(0, scale, 1000)


dist = DoubleCosine(c=c, b=scale)
#dist = stats.cosine(loc=c, scale=c/(np.pi))
#dist = stats.cosine(loc=c, scale=(2*np.pi - c)/np.pi)
print(c)
#comp_mean = ((np.pi**2 - 4)* scale + 8*c) / (2*np.pi**2)
#mean = dist.mean()
#print(mean)
#print(comp_mean)
#print(comp_mean/mean)

#plt.plot(x, dist.pdf(x))
#plt.plot(x, dist_cust.pdf(x))
Fc = dist.cdf(c)
Fc1 = dist.dist1.cdf(c)
Fc2 = dist.dist2.cdf(c)


#plt.plot(x, dist_cust.cdf(x))
plt.plot(x, dist.pdf(x))
plt.plot(x, dist.cdf(x))

dn = dist.rvs(size=100000)

print(np.min(dn), np.max(dn))

plt.hist(dn, bins=50, density=True, range=[0, scale], alpha=0.6)
#plt.plot(x, dist.dist1.cdf(x))
#plt.plot(x, dist.dist2.cdf(x))
#
plt.show()