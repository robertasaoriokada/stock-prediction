import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

def dm_test(real, p1, p2, h=1, loss="se"):
    """H0: mesma acurácia. dm>0 => modelo 2 melhor (modelo 1 tem perda maior)."""
    real, p1, p2 = map(lambda a: np.asarray(a, float), (real, p1, p2))
    e1, e2 = real - p1, real - p2
    d = e1**2 - e2**2 if loss == "se" else np.abs(e1) - np.abs(e2)
    n, dbar = len(d), d.mean()
    g = lambda k: np.sum((d[k:] - dbar) * (d[:n - k] - dbar)) / n
    var = g(0) + 2 * sum((1 - k / h) * g(k) for k in range(1, h))
    dm = dbar / np.sqrt(var / n)
    dm *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)      # Harvey et al. (1997)
    return dm, 2 * stats.t.sf(abs(dm), df=n - 1)

def dm_vs_naive(real, naive, preds, h, acao, horizonte):
    """preds: dict {nome_modelo: previsões}. dm>0 => modelo melhor que o Naïve."""
    real, naive = np.asarray(real, float), np.asarray(naive, float)
    rmse_n = np.sqrt(np.mean((real - naive) ** 2))
    linhas = []
    for nome, p in preds.items():
        p = np.asarray(p, float)
        assert len(p) == len(real) == len(naive), f"{acao}/{nome}: tamanhos diferentes"
        dm, pv = dm_test(real, naive, p, h=h)
        rmse_m = np.sqrt(np.mean((real - p) ** 2))
        linhas.append(dict(acao=acao, horizonte=horizonte, modelo=nome, n=len(real),
                           rmse=rmse_m, rmse_naive=rmse_n, skill=1 - rmse_m / rmse_n,
                           dm=dm, p=pv))
    return pd.DataFrame(linhas)

def holm_por_horizonte(tab):
    tab = tab.copy()
    tab["p_holm"] = tab.groupby("horizonte")["p"].transform(
        lambda s: multipletests(s.fillna(1.0), method="holm")[1])
    tab["bate_naive"] = (tab["dm"] > 0) & (tab["p_holm"] < 0.05)
    return tab