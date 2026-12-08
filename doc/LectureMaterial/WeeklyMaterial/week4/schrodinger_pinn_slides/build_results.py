"""Build the Beamer figures/tables from a complete solver run in the parent folder.

Run from any directory: python schrodinger_pinn_slides/build_results.py
Then compile main.tex twice from schrodinger_pinn_slides.
"""
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
import schrodinger_tunnelling as st


def sci(value, digits=1):
    base, exp = f'{value:.{digits}e}'.split('e')
    return rf'${base}\times10^{{{int(exp)}}}$'


def table(name, columns, header, rows):
    text = ('\\begin{center}\n\\begin{tabular}{'+columns+'}\n\\toprule\n'
            +header+' \\\\\n\\midrule\n'
            +'\n'.join(' & '.join(row)+' \\\\' for row in rows)
            +'\n\\bottomrule\n\\end{tabular}\n\\end{center}\n')
    (HERE/'tables'/name).write_text(text)


def main():
    data = np.load(ROOT/'schrodinger_tunnelling_data.npz')
    results = json.loads((ROOT/'schrodinger_tunnelling_results.json').read_text())
    (HERE/'figures').mkdir(exist_ok=True)
    (HERE/'tables').mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':13,'axes.grid':True,'grid.alpha':0.2,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'legend.frameon':False,'pdf.fonttype':42})
    colors = ['#777777','#AA7722','#BB5566','#004488']
    def finish(fig,name):
        fig.tight_layout()
        fig.savefig(HERE/'figures'/name,bbox_inches='tight')
        plt.close(fig)
    fig,ax = plt.subplots(figsize=(4.8,3.5))
    ax.plot([-3,0,0,1,1,4],[0,0,10,10,0,0],color='#004488',lw=2)
    ax.axhline(5,color='#BB5566',ls='--',label='$E=5$')
    ax.fill_between([0,1],[10,10],alpha=.12,color='#004488')
    ax.set(xlabel='$x$',ylabel='$V(x)$',ylim=(-.6,12),xticks=[-3,0,1,4])
    ax.legend(loc='upper right'); finish(fig,'barrier.pdf')

    x = data['x']
    fig,ax = plt.subplots(figsize=(10,4.3))
    ax.axvspan(0,1,color='grey',alpha=.13)
    for component,color,label in [('real','#004488','Re'),('imag','#BB5566','Im')]:
        ax.plot(x,getattr(data['psi_E5_exact'],component),color=color,lw=2,label=f'Exact, {label}')
        ax.plot(x,getattr(data['psi_E5'],component),'--',color=color,lw=1.5,label=f'PINN, {label}')
    ax.set(xlabel='$x$',ylabel=r'$\psi(x)$'); ax.legend(ncol=2)
    finish(fig,'wavefunction.pdf')

    fig,ax = plt.subplots(figsize=(10,4.3))
    for key,label,color in zip(['x','xf','xk','xfk'],
            ['$x$ only','Fourier features','Squared features','Both'],colors):
        ax.semilogy(x,abs(data['abl_'+key]-data['abl_exact'])+1e-16,color=color,label=label,lw=1.8)
    ax.axvspan(0,1,color='grey',alpha=.13)
    ax.set(xlabel='$x$',ylabel=r'$|\psi_\theta-\psi_{\mathrm{exact}}|$')
    ax.legend(ncol=2); finish(fig,'features.pdf')

    fig,ax = plt.subplots(figsize=(10,4.3))
    energies = np.sort(np.r_[np.linspace(.5,22,450),10.])
    ax.plot(energies,[st.exact_T(e) for e in energies],color='black',label='Exact')
    ax.plot(data['scan'][:,0],data['scan'][:,2],'o',color='#004488',label='PINN',ms=7)
    ax.axvline(10,color='grey',ls=':',label='$E=V_0$')
    ax.set(xlabel='$E$',ylabel='Transmission $T$',ylim=(0,1.05))
    ax.legend(); finish(fig,'transmission.pdf')

    fig,ax = plt.subplots(figsize=(5.5,4.7))
    a,te,tn = data['thick'].T
    ax.semilogy(a,te,'o-',color='black',label='Exact')
    ax.semilogy(a,tn,'s--',color='#004488',label='PINN')
    ax.set(xlabel='Barrier width $a$',ylabel='Transmission $T$',xticks=a)
    ax.legend(); finish(fig,'thickness.pdf')

    def find_pinn(E,inputs='xfk',a=1.):
        matches = [r for r in results['pinn'] if r['config']['E']==E
                   and r['config']['inputs']==inputs and r['config']['a']==a
                   and r['config']['width']==32 and r['config']['depth']==3]
        assert len(matches)==1,(E,inputs,a)
        return matches[0]
    rows = []
    for e in data['scan'][:,0]:
        r = find_pinn(float(e)); d = r['diagnostics']
        rows.append([f'{e:.2f}',f"{r['T_exact']:.5f}",f"{r['T']:.5f}",
                     f"{100*r['relative_T_error']:+.2f}\\%",sci(d['validation_residual_mse']),
                     f"{d['probability_defect']:+.4f}"])
    table('energy.tex','rrrrrr',r'$E$ & Exact $T$ & PINN $T$ & Relative error & $\mathcal E_{\rm val}$ & $R+T-1$',rows)
    rows = []
    for a in data['thick'][:,0]:
        r=find_pinn(5.,a=float(a))
        rows.append([f'{a:g}',sci(r['T_exact'],2),f"{100*r['relative_T_error']:+.2f}\\%"])
    table('thickness.tex','rrr',r'$a$ & Exact $T$ & Rel. error',rows)
    rows=[]
    for inputs in ('x','xfk'):
        r = find_pinn(8.,inputs)
        rows.append([rf'\texttt{{{inputs}}}','PINN','---','---',sci(r['rms'],2),f"{r['T']:.5f}"])
        for n,noise in [(40,0.),(80,0.),(80,.05)]:
            r=next(r for r in results['supervised'] if r['config']['inputs']==inputs
                   and r['config']['n_data']==n and r['config']['noise']==noise)
            rows.append([rf'\texttt{{{inputs}}}','Data',str(n),f'{noise:g}',
                         sci(r['rms'],2),f"{r['T']:.5f}"])
    table('supervised.tex','llrrrr',r'Features & Loss & $N_d$ & $\sigma$ & RMS error & $T$',rows)
    print('Built 5 figures and 3 tables from',len(results['pinn']),'PINN runs and',len(results['supervised']),'data fits.')


if __name__=='__main__':
    main()
