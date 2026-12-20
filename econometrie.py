import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import jarque_bera
from statsmodels.stats.diagnostic import het_arch
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.stattools import adfuller


def rendements_log(prix):
    return np.log(prix.dropna()).diff().dropna()

def test_adf(serie, alpha):
    lignes = []
    for col in serie.columns:
        stat, p = adfuller(serie[col])[:2]
        lignes.append({"actif": col, "stat_adf": stat, "p_valeur": p,"stationnaire": p < alpha})
    return pd.DataFrame(lignes).set_index("actif")


def test_normalite(serie, alpha):
    lignes = []
    for col in serie.columns:
        stat, p = jarque_bera(serie[col])
        lignes.append({"actif": col, "stat_jb": stat, "p_valeur": p,"normal": p >= alpha})
    return pd.DataFrame(lignes).set_index("actif")


def test_arch(serie, alpha):
    lignes = []
    for col in serie.columns:
        stat, p = het_arch(serie[col] - serie[col].mean(), nlags=10)[:2]
        lignes.append({"actif": col, "stat_arch": stat, "p_valeur": p,"effet_arch": p < alpha})
    return pd.DataFrame(lignes).set_index("actif")


def calcul_vif(serie):
    X = sm.add_constant(serie)
    lignes = [{"actif": col, "VIF": variance_inflation_factor(X.values, i)}
              for i, col in enumerate(X.columns) if col != "const"]
    return pd.DataFrame(lignes).set_index("actif")


def filtrer(prix, alpha, vif_max):
    rets = rendements_log(prix)
    adf = test_adf(rets, alpha)

    admis = []
    for col in rets.columns:
        if adf.loc[col, "stationnaire"]:
            admis.append(col)

    return admis