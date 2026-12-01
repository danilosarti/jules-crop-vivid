import json,numpy as np,matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm, to_rgb
import matplotlib.cm as cm
from matplotlib.patches import Rectangle
d=json.load(open('imp_ci.json'))
labels=d['labels']; RESP=d['resp']
med=np.array(d['median']); lo=np.array(d['lo']); hi=np.array(d['hi'])
vmax=med.max()
vnorm=PowerNorm(gamma=0.5,vmin=0,vmax=vmax)
# relative CI half-width as uncertainty
rel=((hi-lo)/2.0)/np.clip(med,1e-9,None)
UMAX=0.7
def unc_norm(u): return np.clip(u/UMAX,0,1)
GREY=np.array(to_rgb('#9a9a9a'))
def vsup_color(value, u):
    base=np.array(cm.magma(vnorm(value))[:3])
    a=unc_norm(u)          # 0 certain -> base ; 1 uncertain -> grey, desaturated
    col=(1-a)*base + a*GREY
    return tuple(col)

fig=plt.figure(figsize=(13.5,5.2))
gs=fig.add_gridspec(1,4,width_ratios=[1,1,1,0.9],wspace=0.35)

for pi,r in enumerate(RESP):
    ax=fig.add_subplot(gs[0,pi])
    o=np.argsort(med[:,pi])      # ascending so largest on top
    yy=np.arange(len(o))
    for k,i in enumerate(o):
        c=vsup_color(med[i,pi],rel[i,pi])
        ax.add_patch(Rectangle((0,k-0.4),1,0.8,facecolor=c,edgecolor='0.35',lw=0.6))
        ax.text(1.08,k,f"{med[i,pi]:.2f}  [{lo[i,pi]:.2f}, {hi[i,pi]:.2f}]",va='center',fontsize=7.5)
    ax.set_yticks(yy); ax.set_yticklabels([labels[i] for i in o],fontsize=8.5)
    ax.set_xlim(0,3.2); ax.set_ylim(-0.6,len(o)-0.4); ax.set_xticks([])
    for s in ['top','right','bottom']: ax.spines[s].set_visible(False)
    ax.set_title(r,fontsize=12,fontweight='bold')
# 2D VSUP legend
axl=fig.add_subplot(gs[0,3])
NV,NU=40,40
vv=np.linspace(0,vmax,NV); uu=np.linspace(0,UMAX,NU)
img=np.zeros((NU,NV,3))
for a in range(NU):
    for b in range(NV):
        img[a,b]=vsup_color(vv[b],uu[a])
axl.imshow(img,origin='lower',extent=[0,1,0,1],aspect='auto')
axl.set_xlabel('Importance  (√-scaled)',fontsize=9)
axl.set_ylabel('Relative uncertainty\n(bootstrap 95% CI half-width / value)',fontsize=8.5)
axl.set_xticks([0,0.5,1]); axl.set_xticklabels(['0',f'{vmax/2:.1f}',f'{vmax:.1f}'],fontsize=8)
axl.set_yticks([0,0.5,1]); axl.set_yticklabels(['0','0.35','0.70'],fontsize=8)
axl.set_title('VSUP legend',fontsize=10)
fig.suptitle('Variable importance with value-suppressing uncertainty encoding (VSUP)',fontsize=12.5)
fig.tight_layout(rect=[0,0,1,0.95])
fig.savefig('figs/Fig9_VSUP_importance.png',dpi=300); plt.close(fig)
print("saved figs/Fig9_VSUP_importance.png")
