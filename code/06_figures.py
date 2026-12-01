import json,numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
from sklearn.metrics import r2_score,mean_squared_error
import os
os.makedirs('figs',exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.linewidth':0.8})

# ---------- Fig 2: obs vs pred, pooled leave-one-city-out ----------
d=np.load('pred_loco.npz',allow_pickle=True)
Y=d['Y'];P=d['P'];RESP=list(d['resp'])
name={'stem':'SDM','leaf':'LDM','grain':'GDM'}
order=['grain','leaf','stem']  # GDM, LDM, SDM
fig,axes=plt.subplots(1,3,figsize=(13.5,4.4))
for ax,r in zip(axes,order):
    i=RESP.index(r);yt=Y[:,i];yp=P[:,i]
    hb=ax.hexbin(yt,yp,gridsize=45,cmap='viridis',mincnt=1,bins='log')
    lim=[min(yt.min(),yp.min()),max(yt.max(),yp.max())]
    ax.plot(lim,lim,'--',color='red',lw=1.3)
    ax.set_xlim(lim);ax.set_ylim(lim)
    r2=r2_score(yt,yp);rmse=np.sqrt(mean_squared_error(yt,yp))
    ax.set_title(f"{name[r]}",fontsize=13,fontweight='bold')
    ax.set_xlabel('JULES-crop simulated (t ha$^{-1}$)')
    ax.set_ylabel('Emulator predicted (t ha$^{-1}$)')
    ax.text(0.05,0.93,f"$R^2$ = {r2:.2f}\nRMSE = {rmse:.2f}",transform=ax.transAxes,
            va='top',ha='left',fontsize=11,bbox=dict(boxstyle='round',fc='white',ec='0.6',alpha=0.9))
fig.suptitle('Leave-one-city-out: simulated vs. emulator-predicted dry matter (unseen locations)',fontsize=12)
fig.tight_layout(rect=[0,0,1,0.96])
fig.savefig('figs/Fig2_obs_pred_LOCO.png',dpi=300);plt.close(fig)

# ---------- Validation bar figure ----------
v2=json.load(open('validate2.json'));fm=json.load(open('final_metrics.json'))
scheme={'Random split':v2['random_test'],'Leave-one-city-out':fm['loco'],'Leave-one-year-out':v2['leave_one_year_out']}
outs=['SDM','LDM','GDM'];schemes=list(scheme.keys())
fig,ax=plt.subplots(figsize=(8,4.6));x=np.arange(len(outs));w=0.26
cols=['#9ecae1','#4292c6','#08519c']
for si,s in enumerate(schemes):
    vals=[scheme[s][o]['R2'] for o in outs]
    ax.bar(x+(si-1)*w,vals,w,label=s,color=cols[si],edgecolor='0.3',lw=0.5)
    for xi,vv in zip(x+(si-1)*w,vals): ax.text(xi,vv+0.01,f"{vv:.2f}",ha='center',va='bottom',fontsize=8.5)
ax.set_xticks(x);ax.set_xticklabels(outs);ax.set_ylabel('Out-of-sample $R^2$');ax.set_ylim(0,1)
ax.axhline(0,color='k',lw=0.6);ax.legend(frameon=False,fontsize=9.5,loc='lower right')
ax.set_title('Emulator generalization under random, city-blocked and year-blocked validation')
fig.tight_layout();fig.savefig('figs/Fig3_validation_R2.png',dpi=300);plt.close(fig)

# ---------- VIVID heatmaps (common scales) ----------
from matplotlib.colors import PowerNorm
vo=json.load(open('vivid_out.json'))
labels=vo['labels'];imp=np.array(vo['imp']);H=np.array(vo['H']);RES=vo['resp']
imax=imp.max();hmax=H.max()
inorm=PowerNorm(gamma=0.5,vmin=0,vmax=imax)   # reveal secondary structure, keep ranking
def heatmap(k,rname,fname):
    o=np.argsort(-imp[:,k]);lab=[labels[i] for i in o];n=len(o)
    M=np.full((n,n),np.nan);D=np.full((n,n),np.nan)
    for a in range(n):
        D[a,a]=imp[o[a],k]
        for b in range(n):
            if a!=b: M[a,b]=H[o[a],o[b],k]
    fig,ax=plt.subplots(figsize=(8.2,6.2))
    im1=ax.imshow(M,cmap='viridis',vmin=0,vmax=hmax)
    im2=ax.imshow(D,cmap='magma',norm=inorm)
    ax.set_xticks(range(n));ax.set_yticks(range(n))
    ax.set_xticklabels(lab,rotation=45,ha='right',fontsize=9);ax.set_yticklabels(lab,fontsize=9)
    for a in range(n):
        for b in range(n):
            v=D[a,b] if a==b else M[a,b]
            if not np.isnan(v):
                dark = (a==b and inorm(v)<0.6) or (a!=b and v<hmax*0.6)
                ax.text(b,a,f"{v:.2f}",ha='center',va='center',fontsize=6.5,
                        color='white' if dark else 'black')
    ax.set_title(f"Variable importance & interactions — {rname}",fontsize=12,pad=10)
    cb2=fig.colorbar(im1,ax=ax,fraction=0.046,pad=0.04)
    cb2.set_label('Interaction strength (off-diagonal)',fontsize=8.5);cb2.ax.tick_params(labelsize=7.5)
    cb1=fig.colorbar(im2,ax=ax,fraction=0.046,pad=0.10)
    cb1.set_label('Importance (diagonal, √-scaled)',fontsize=8.5);cb1.ax.tick_params(labelsize=7.5)
    fig.subplots_adjust(left=0.18,right=0.86,bottom=0.18,top=0.92)
    fig.savefig(fname,dpi=300);plt.close(fig)
for k,r in enumerate(RES):
    heatmap(k,r,f'figs/Heatmap_{r}.png')

# ---------- VIVID interaction networks (common scales) ----------
def network(k,rname,fname):
    n=len(labels);G=nx.Graph()
    for i in range(n): G.add_node(i)
    thr=hmax*0.35
    for i in range(n):
        for j in range(i+1,n):
            if H[i,j,k]>=thr: G.add_edge(i,j,w=H[i,j,k])
    pos=nx.circular_layout(G)
    fig,ax=plt.subplots(figsize=(7,6))
    sizes=[300+2600*np.sqrt(imp[i,k]/imax) for i in range(n)]
    ncolors=[plt.cm.magma(inorm(imp[i,k])) for i in range(n)]
    nx.draw_networkx_nodes(G,pos,node_size=sizes,node_color=ncolors,
                           edgecolors='0.3',linewidths=0.8,ax=ax)
    for (a,b,dd) in G.edges(data=True):
        ax.plot([pos[a][0],pos[b][0]],[pos[a][1],pos[b][1]],'-',color='#2171b5',
                lw=0.5+5*(dd['w']/hmax),alpha=0.55,zorder=0)
    for i in range(n):
        ax.text(pos[i][0],pos[i][1]-0.12,labels[i],ha='center',va='top',fontsize=8.5)
    ax.set_title(f"Interaction network — {rname}",fontsize=12);ax.axis('off')
    sm=plt.cm.ScalarMappable(cmap='magma',norm=inorm);sm.set_array([])
    cb=fig.colorbar(sm,ax=ax,fraction=0.04,pad=0.02);cb.set_label('Variable importance',fontsize=8)
    fig.tight_layout();fig.savefig(fname,dpi=300);plt.close(fig)
for k,r in enumerate(RES):
    network(k,r,f'figs/Network_{r}.png')
print("figures written:",sorted(os.listdir('figs')))
