import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import vonmises, beta, lognorm
import scipy.stats as stats
import math

dist_name = 'custom'

gamma = np.pi/4

class InvDist:
        def __init__(self, dist_type, **kwargs):
            self.dist = dist_type(**kwargs)
        def pdf(self, x, *args, **kwargs):
            return self.dist.pdf(-x, *args, **kwargs)
        def rvs(self, *args, **kwargs):
            return -self.dist.rvs(*args, **kwargs)
        
        # forward all other methods to the underlying dist
        def __getattr__(self, name):
            return getattr(self.dist, name)

xl  = np.linspace(0, np.pi, 1000)
xr = np.linspace(-np.pi, 0, 1000)

x = np.concatenate([xr, xl], axis=0)


def dist_pdf(xl, xr): 
    return np.concatenate([dist_r.pdf(xr), dist_l.pdf(xl)], axis=0)/2

if dist_name == 'vonmises':
    k = 8
    scale = 1
    dist_l = vonmises(loc=gamma, kappa=k, scale=scale)
    dist_r = vonmises(loc=-gamma, kappa=k, scale=scale)

    def dist_pdf(xl, xr): 
        x = np.concatenate([xr, xl], axis=0)
        return (dist_r.pdf(x) + dist_l.pdf(x))/2
    
elif dist_name == 'beta':
    loc = 0.05
    mu = gamma
    scale = np.pi
    g = gamma/scale
    a = 6
    # b = (1-g)/g*a + 2 -1/g # MODE = gamma / np.pi
    #b = (1-g) * a / g 
    b = (scale - mu + loc) / (mu - loc) * a 

    print(b, loc, g)

    params = dict(a=a, b=b, loc=loc, scale=scale)

    dist_l = beta(**params)
    dist_r = InvDist(dist_type=beta, **params)

    print(f"mean: {dist_l.mean()} [{(a/(a+b) )*scale + loc }] [{g}] [{gamma}]")
    # dist_r = beta(a=p2, b=p1, loc=-np.pi, scale=np.pi)

elif dist_name == 'lognorm':
    # Params of the LogNormal
    #loc = 1
    mu_x = gamma
    sigma_x = 0.6
    #sigma = 0.3

    # these are the params of the underlying normal distribution
    mu = math.log(mu_x**2 / math.sqrt(mu_x**2 + sigma_x**2))
    sigma = math.sqrt(math.log(1 + sigma_x**2 / mu_x**2))

    #mu = math.log(mu_x + loc) - sigma**2 / 2
    #print(f"{mu=} vs {mu2=}")
    #sigma_x = math.sqrt((math.exp(sigma**2) - 1) * (math.exp(2*mu + sigma**2)))

    params = dict(s=sigma, loc=0, scale=math.exp(mu))
    #loc = mu_x - math.exp(0.5) * scale 
    #params = dict(s=1, loc=0, scale=1)

    dist_l = lognorm(**params)
    dist_r = InvDist(dist_type=lognorm, **params)

    print(f"mean: {dist_l.mean()=} [{mu_x=}] [{mu=}]")
    print(f"std: {dist_l.std()=}")

elif dist_name == "gamma":
    loc=0.1
    th = 0.1
    a = (gamma-loc)/th 
    params=dict(a=a, scale=th, loc=loc)
    dist_l = stats.gamma(**params)
    dist_r = InvDist(dist_type=stats.gamma, **params)

    print(f"mean: {dist_l.mean()=} [{a*th=}]")
    print(f"std: {dist_l.std()=} [{math.sqrt(a)*th=}]")
    print(f"{dist_l.ppf(0.99)=}")

elif dist_name == "cauchy":
    x0 = gamma
    g = 0.2

    dist_l = stats.cauchy(loc=x0, scale=g)
    dist_r = InvDist(dist_type=stats.cauchy, loc=x0, scale=g)
    
    print(f"{dist_l.ppf(0.99)=}")

elif dist_name == "fisk":
    mu = gamma
    beta = 3
    alpha = 1 #beta / np.pi * mu * math.sin(np.pi / beta)

    params = dict(c=beta, scale=alpha)

    dist_l = stats.fisk(**params)
    dist_r = InvDist(dist_type=stats.fisk, **params)

    print(f"mean: {dist_l.mean()=}")

elif dist_name == "custom":
    
    class DoubleCosine(stats.rv_continuous):
        def __init__(self, c=np.pi, a=0, b=2*np.pi):
            super().__init__()
            self.a = a
            self.b = b
            self.scale = (b-a)/(2*np.pi)
            self.loc = np.pi / self.scale + a
            self.start = a
            self.end = 2*np.pi*self.scale
            self.c = c
            self.scale1 = (self.c - self.start)/np.pi
            self.scale2 = (self.end - self.c)/np.pi
            self.dist1 = stats.cosine(loc=c+self.start, scale=self.scale1)
            self.dist2 = stats.cosine(loc=c+self.start, scale=self.scale2)
        
        def _pdf(self, x):

            x = np.asarray(x)

            c = self.c

            out = np.empty_like(x)
            out[x <= c] = self.dist1.pdf(x[x <= c]) * self.scale1 * 2
            out[x > c] = self.dist2.pdf(x[x > c]) * self.scale2 * 2

            return out
        
        def _cdf(self, x):
            x = np.asarray(x)

            c = self.c

            out = np.empty_like(x)
            out[x <= c] = self.dist1.cdf(x[x <= c]) *  self.scale1 * 2
            Fc1 = self.dist1.cdf(c)
            Fc2 = self.dist2.cdf(c)
            out[x > c] = (self.dist2.cdf(x[x > c]) - Fc2) * self.scale2 * 2 + Fc1 * self.scale1 * 2

            return out

        def  _stats(self):
            m = ((np.pi**2 - 4)* self.scale * 2 * np.pi + 8*self.c) / (2*np.pi**2)
            v = None
            s = None
            k = None
            return m, v, s, k
        
        def _ppf(self, q):

            q = np.asarray(q)

            c = self.c

            out = np.empty_like(q)
            Fc1 = self.dist1.cdf(c)
            Fc2 = self.dist2.cdf(c)
            out[q <= Fc1 * self.scale1 * 2] = self.dist1.ppf(q[q <= Fc1 * self.scale1 * 2] / self.scale1 / 2)
            out[q > Fc1 * self.scale1 * 2] = self.dist2.ppf((q[q > Fc1 * self.scale1 * 2] - Fc1 * self.scale1 * 2) / self.scale2 / 2 + Fc2) 

            return out
        
        def _rvs(self, size, *args, **kwargs):

            u = np.random.uniform(0, 1, size)
            Fc1 = self.dist1.cdf(self.c)
            Fc2 = self.dist2.cdf(self.c)
            Fc = Fc1 * self.scale1 * 2

            x = np.empty(size)
            x[u <= Fc] = self.dist1.ppf(u[u <= Fc] / self.scale1 / 2)
            x[u > Fc] = self.dist2.ppf((u[u > Fc] - Fc) / self.scale2 / 2 + Fc2) 

            return x
            
    mu = gamma
    s = np.pi
    params = dict(c=mu, a=0, b=s)
        
    dist_l = DoubleCosine(**params)
    dist_r = InvDist(dist_type=DoubleCosine, **params)

    print(dist_l.mean(), gamma)


# Plot the histogram of the samples

# Plot the actual DoG distribution for comparison

dl = dist_l.rvs(size=1000)
dr = dist_r.rvs(size=1000)

y = dist_l.pdf(xl)

fig = plt.figure(figsize=(12, 6))

left = plt.subplot(121)

right = plt.subplot(122, projection='polar')



ticks = [0, 0.15, 0.3]


for ax in left, right:

    ax.hist(dl, bins=math.floor(math.sqrt(len(dl))), range=[min(xl), max(xl)], density=True, alpha=0.4, color='g')
    ax.hist(dr, bins=math.floor(math.sqrt(len(dr))), range=[min(xr), max(xr)], density=True, alpha=0.4, color='orange')
    ax.hist(np.concatenate([dl, dr], axis=0), bins=math.floor(math.sqrt(len(dl)+len(dr))), range=[min(xr), max(xl)], density=True, alpha=0.6, color='blue')
    ax.plot(xl, dist_l.pdf(xl), 'g', lw=2)
    ax.plot(xr, dist_r.pdf(xr), 'orange', lw=2)
    ax.plot(x, dist_pdf(xl, xr), 'red', lw=2)

    ax.set_yticks(ticks)

left.set_xlim(min(xr), max(xl))
left.grid(True)

left.set_title("Cartesian plot")
right.set_theta_offset(np.pi/2)
right.set_title("Polar plot")

plt.show()