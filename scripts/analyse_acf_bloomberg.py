"""Analyse des séries journalières ; --simulate pour une démonstration GARCH."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import linregress
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))  # comme les autres scripts : marche sans pip install -e .
from pi2.analysis.acf import acf, confidence_band, ljung_box, plot_acf_pacf
from pi2.data.bloomberg import load_bloomberg_csv, compute_returns, volatility_proxies


def _proxies(r: pd.Series) -> pd.DataFrame:
    """Solution temporaire locale si le module partagé reste un stub."""
    return pd.DataFrame({'abs_r':r.abs(),'r2':r**2,'rv':(r**2).rolling(20).sum()})


def _load(path: Path) -> pd.Series:
    try:
        return compute_returns(load_bloomberg_csv(path)['px_last']).dropna()
    except NotImplementedError:
        print('Chargeur temporaire :',path.name)
        df = pd.read_csv(path,sep=None,engine='python') if path.suffix.lower()=='.csv' else pd.read_excel(path)
        df.columns = df.columns.str.strip().str.lower()
        p = pd.Series(pd.to_numeric(df['px_last'].astype(str).str.replace(',','.',regex=False),errors='coerce').values,index=pd.to_datetime(df['date'],errors='raise'))
        p = p[~p.index.duplicated(keep='last')].sort_index().dropna()
        if (p<=0).any(): raise ValueError('Prix non positifs')
        return np.log(p).diff().dropna()


def _source(path: Path) -> str:
    """Source des données d'après le nom du fichier (les fichiers *_yahoo viennent de download_free_data.py)."""
    return 'Yahoo Finance (gratuit) et non Bloomberg' if 'yahoo' in path.stem.lower() else 'Bloomberg'


def _simulate() -> pd.Series:
    """GARCH(1,1) stationnaire, innovations normales, graine fixe."""
    z = np.random.default_rng(162).normal(size=3500)
    r = np.zeros(len(z)); v = .0001
    for t in range(1,len(z)):
        v = .000002 + .12*r[t-1]**2 + .86*v
        r[t] = np.sqrt(v)*z[t]
    return pd.Series(r[500:])


def analyse(r: pd.Series, name: str, source: str, output: Path, nlags: int) -> list[dict]:
    """Produit figures et statistiques pour les rendements et trois proxys."""
    try: proxies = volatility_proxies(r)
    except NotImplementedError: proxies = _proxies(r)
    series = pd.concat([r.rename('r'),proxies],axis=1)
    rows = []
    for col in ['r','abs_r','r2','rv']:
        x = series[col].dropna().to_numpy(); k = min(nlags,len(x)-1)
        if k < 2: raise ValueError('Série trop courte')
        rho = acf(x,k); band = confidence_band(len(x))
        fig = plot_acf_pacf(x,k,f'{name} — {col} ({source})')
        fig.savefig(output/'figures'/f'ilyasse_{name}_{col}.png',dpi=150); plt.close(fig)
        lags = np.arange(1,k+1); mask = rho[1:]>0
        fit = linregress(np.log(lags[mask]),np.log(rho[1:][mask])) if mask.sum()>=3 else None
        if fit is not None:
            fig, ax = plt.subplots(figsize=(7,4)); ax.loglog(lags[mask],rho[1:][mask],'o',label='ACF positive')
            ax.loglog(lags,np.exp(fit.intercept)*lags**fit.slope,label='Ajustement descriptif'); ax.legend(); ax.set(xlabel='Retard',ylabel='ACF',title=f'{name} — {col} ({source})'); fig.tight_layout()
            fig.savefig(output/'figures'/f'ilyasse_{name}_{col}_loglog.png',dpi=150); plt.close(fig)
        for lag, row in ljung_box(x,sorted(set([min(10,k),min(20,k),k]))).iterrows():
            rows.append(dict(serie=name,source=source,variable=col,test='Ljung-Box',lag=lag,n=len(x),statistique=row.lb_stat,p_value=row.lb_pvalue,n_lags_significatifs=int((np.abs(rho[1:])>band).sum()),nlags=k,exposant=-fit.slope if fit else np.nan,r2_regression=fit.rvalue**2 if fit else np.nan,n_lags_positifs=int(mask.sum())))
    return rows


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--simulate',action='store_true'); parser.add_argument('--source',default=None,help='source affichée ; par défaut déduite du nom du fichier (*_yahoo = Yahoo Finance)'); parser.add_argument('--data',type=Path,default=Path('data/raw')); parser.add_argument('--output',type=Path,default=Path('reports')); parser.add_argument('--nlags',type=int,default=60); args=parser.parse_args()
    if args.nlags<2: parser.error('--nlags doit être >= 2')
    (args.output/'figures').mkdir(parents=True,exist_ok=True)
    rows=[]
    if args.simulate: rows=analyse(_simulate(),'garch_simule','simulation GARCH',args.output,args.nlags)
    else:
        paths=sorted(p for p in args.data.iterdir() if p.suffix.lower() in ('.csv','.xlsx'))
        if not paths: parser.error('Aucune donnée : utiliser --simulate ou fournir des CSV')
        for path in paths: rows.extend(analyse(_load(path),path.stem,args.source or _source(path),args.output,args.nlags))
    dest=args.output/('ilyasse_acf_simulation.csv' if args.simulate else 'ilyasse_acf_resultats.csv'); pd.DataFrame(rows).to_csv(dest,index=False); print(dest)


if __name__=='__main__': main()
