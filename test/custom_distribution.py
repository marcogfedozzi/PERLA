import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt

from mimoEnv.scene_composition.utils import DoubleCosine, InvDist
 
plt.rcParams["text.usetex"] = True
#plt.style.use("seaborn-v0_8") # ggplot
plt.style.use("./plot.mplstyle")

scale = np.pi #np.pi
#c = 0.3 * scale
c = 20/180 * np.pi
x = np.linspace(0, scale, 1000)


dist = DoubleCosine(c=c, b=scale)
dist_r = InvDist(DoubleCosine, c=c, b=scale)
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
plt.plot(x, dist.pdf(x), label="pdf")
plt.plot(x, dist.cdf(x), label="cdf")

dn = dist.rvs(size=100000)

print(np.min(dn), np.max(dn))

plt.hist(dn, bins=50, density=True, range=[0, scale], alpha=0.6, label="samples")
plt.xticks([0, np.pi/2, np.pi], labels=["$0$", r'$\frac{1}{2}\pi$', r'$\pi$'])
plt.yticks([0, 0.5, 1])
#plt.title("DoubleCosine distribution")
plt.legend()

plt.savefig("results/distributions/double_cosine.pdf")

#plt.plot(x, dist.dist1.cdf(x))
#plt.plot(x, dist.dist2.cdf(x))
#
#plt.show()

plt.close()

ax = plt.subplot(111, projection='polar')

dn_pl = dn[:1000]
dn_pr = dist_r.rvs(size=len(dn_pl))

ax.scatter(dn_pl, np.random.uniform(0.3, 1, len(dn_pl)), alpha=0.1, linewidths=0.0, label="left")
ax.scatter(dn_pr, np.random.uniform(0.3, 1, len(dn_pl)), alpha=0.1, linewidths=0.0, label="right")
ax.grid(True)
#ax.set_title("DoubleCosine placement")
ax.set_theta_offset(np.pi/2)
ax.set_rticks([0, 0.3, 1])
ax.set_yticklabels(["MIMo", "min", "max"])
ax.set_xticks([0, np.pi/2, np.pi, 1.5*np.pi], labels=["$0$", r'$\frac{1}{2}\pi$', r'$\pi$', r'$\frac{3}{2}\pi$'])
ax.set_rlabel_position(+22.5)
plt.setp(ax.yaxis.get_majorticklabels(), ha="left", va="top")
plt.setp(ax.xaxis.get_majorticklabels(), ha="center", va="center")
ax.legend(loc="upper right", bbox_to_anchor=(1.25,1.1))
ax.get_legend().legend_handles[0].set_alpha(1)
ax.get_legend().legend_handles[1].set_alpha(1)

#for label in ax.yaxis.get_majorticklabels()[1:]:
#    plt.setp(label, ha="left", va="top")
#ax.set_xticklabels([])
plt.savefig("results/distributions/double_cosine_samples.pdf")

plt.show()
