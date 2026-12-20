import numpy as np
import pandas as pd
from arch import arch_model
from arch.bootstrap import StationaryBootstrap
from scipy.optimize import minimize

from config import JOURS, REBAL, BORNE_MAX, COUT, TRAIN, VALID, TEST, FENETRES
from sklearn.covariance import LedoitWolf
import warnings

STRAT = "Min. variance GARCH"
EMPIRIQUE = "Min. variance empirique"
EWMA = "Min. variance EWMA"
LW = "Min. variance Ledoit-Wolf"
MODELES = {STRAT: 'garch', EMPIRIQUE: 'empirique', EWMA: 'ewma', LW: 'lw'}


def covariance(passe, modele, horizon=REBAL):
    if modele == 'empirique':
        return passe.cov().to_numpy() * JOURS
    if modele == 'lw':
        return LedoitWolf().fit(passe).covariance_ * JOURS
    if modele == 'ewma':
        x = passe.to_numpy()
        poids = .94 ** np.arange(len(x)-1, -1, -1)
        poids /= poids.sum()
        x = x - poids @ x
        return (x.T * poids) @ x * JOURS
    if modele == 'garch':
        vols, residus = garch(passe, horizon)
        return matrice(vols, residus)
    raise ValueError(f'Modèle inconnu : {modele}')


def vol_conditionnelle(serie):
    "Volatilité conditionnelle GARCH(1,1) de chaque actif (pour l'affichage)."
    vols = {}
    for col in serie.columns:
        res = arch_model(serie[col] * 100, vol="Garch", p=1, q=1,rescale=False).fit(disp="off")
        vols[col] = res.conditional_volatility / 100
    return pd.DataFrame(vols)


def garch(serie, horizon):
    "Volatilité journalière prévue (moyenne sur l'horizon) et résidus standardisés."
    vols, residus = {}, {}
    for col in serie.columns:
        res = arch_model(serie[col] * 100, vol="Garch", p=1, q=1,rescale=False).fit(disp="off")
        if res.convergence_flag != 0:
            raise RuntimeError(f"GARCH non convergé : {col}")
        variance = res.forecast(horizon=horizon).variance.iloc[-1].mean()
        vols[col] = np.sqrt(variance) / 100
        residus[col] = res.std_resid
    return pd.Series(vols), pd.DataFrame(residus)


def matrice(vols, residus):
    "Covariance annualisée : Sigma = D R D (corrélation constante, CCC)."
    sigma = vols.to_numpy()
    R = residus.corr().to_numpy()
    return np.outer(sigma, sigma) * R * JOURS


def opti(cov, borne_max=BORNE_MAX):
    n = len(cov)
    def variance(w):
        return w @ cov @ w

    contrainte = {"type": "eq", "fun": lambda w: np.sum(w) - 1}
    if n * borne_max < 1 - 1e-10:
        raise ValueError("Contraintes irréalisables")
    bornes = [(0.0, borne_max)] * n
    w_depart = np.ones(n) / n
    result = minimize(variance, w_depart, method="SLSQP", jac=lambda w: 2 * cov @ w,
                      constraints=contrainte, bounds=bornes, options={"ftol": 1e-12})
    if not result.success:
        raise RuntimeError(f"Optimisation non convergée : {result.message}")
    return result.x


def backtest(rendements, debut, fin, fenetre, rebalancement, poids_fixes=None, empirique=False, modele=None, cout=COUT, borne_max=BORNE_MAX):
    """
    Simulation jour par jour. Si poids_fixes est None : variance minimale, avec Sigma estimée
    par GARCH (ou par la covariance empirique de la fenêtre si empirique=True).
    Sinon : allocation fixe rebalancée à la même fréquence (benchmark).
    """
    simple = np.expm1(rendements)    
    dates = rendements.loc[debut:fin].index
    X = simple.loc[dates].to_numpy()

    poids = None
    resultats = []
    historique = {}
    previsions = []
    incidents = []
    risques = {}

    for i, date in enumerate(dates):
        turnover = 0.0

        if i % rebalancement == 0:
            if poids_fixes is None:
                pos = rendements.index.get_loc(date)
                if pos < fenetre:
                    raise ValueError(f"Historique insuffisant avant le {date.date()}")
                passe = rendements.iloc[pos - fenetre: pos]    
                methode = modele or ('empirique' if empirique else 'garch')
                try:
                    cov = covariance(passe, methode, rebalancement)
                except RuntimeError as exc:
                    if methode != 'garch':
                        raise
                    incidents.append(str(date.date()) + ': ' + str(exc))
                    warnings.warn(incidents[-1])
                    cov = covariance(passe, 'empirique')
                cible = opti(cov, borne_max)
                variance = cible @ cov @ cible / JOURS
                risques[date] = cible * (cov @ cible) / (cible @ cov @ cible)
                futur = X[i:i+rebalancement] @ cible
                if len(futur) == rebalancement:
                    previsions.append({'Date': date, 'Variance prévue': variance,
                                       'Variance réalisée': np.mean(futur**2),
                                       'Variance prévue 1/N': cov.sum() / (JOURS * len(cible)**2),
                                       'Variance réalisée 1/N': np.mean(X[i:i+rebalancement].mean(axis=1)**2)})
            else:
                cible = poids_fixes

            if poids is not None:
                turnover = np.abs(cible - poids).sum()
            poids = cible
            historique[date] = cible

        rend_brut = poids @ X[i]
        resultats.append({"Date": date, "Rendement": (1 - turnover * cout) * (1 + rend_brut) - 1,
                          "Turnover": turnover})
        poids = poids * (1 + X[i]) / (1 + rend_brut)    # les poids dérivent avec les prix

    df = pd.DataFrame(resultats).set_index("Date")
    df["Valeur_Portefeuille"] = (1 + df["Rendement"]).cumprod() * 100
    df.attrs["previsions"] = pd.DataFrame(previsions)
    df.attrs["incidents"] = incidents
    df.attrs["risques"] = pd.DataFrame(risques, index=rendements.columns).T
    return df, pd.DataFrame(historique, index=rendements.columns).T


def perf(df, rf):
    r = df["Rendement"]
    n = len(r)
    exces = r - rf.loc[r.index]
    cumul = (1 + r).cumprod()
    pic = cumul.cummax().clip(lower=1)

    return {"Rendement annuel": cumul.iloc[-1] ** (JOURS / n) - 1,
        "Volatilité": r.std() * np.sqrt(JOURS),
        "Sharpe": exces.mean() / exces.std() * np.sqrt(JOURS),
        "Max drawdown": (cumul / pic - 1).min(),
        "Turnover annuel": df["Turnover"].sum() / n * JOURS,
        "VaR 95%": -r.quantile(.05), "ES 95%": -r[r <= r.quantile(.05)].mean(),}


def comparer(rets, rf, periode, fenetre, references=None, rebal=REBAL, cout=COUT, borne_max=BORNE_MAX):
    debut, fin = periode
    references = rets if references is None else references
    strategies = {nom: (rets, None, modele) for nom, modele in MODELES.items()}
    strategies['1/N'] = (rets, np.ones(rets.shape[1])/rets.shape[1], None)
    for nom, allocation in {'SPY': {'SPY': 1.}, '60/40 SPY/IEF': {'SPY': .6, 'IEF': .4}}.items():
        if set(allocation).issubset(references.columns):
            base = references[list(allocation)]
            strategies[nom] = (base, np.array(list(allocation.values())), None)
    resultats = {}
    for nom, (base, poids_fixes, modele) in strategies.items():
        df, poids = backtest(base, debut, fin, fenetre, rebal, poids_fixes, modele=modele, cout=cout, borne_max=borne_max)
        resultats[nom] = {'df': df, 'poids': poids, 'perf': perf(df, rf)}
    return resultats


def evaluation_previsions(resultats):
    lignes = {}
    for nom in MODELES:
        p = resultats[nom]['df'].attrs['previsions']
        if p.empty:
            continue
        v = p['Variance prévue 1/N'].clip(lower=1e-12)
        r = p['Variance réalisée 1/N']
        lignes[nom] = {'RMSE variance': np.sqrt(((v-r)**2).mean()), 'MAE variance': (v-r).abs().mean(),
                       'QLIKE': (np.log(v)+r/v).mean()}
    return pd.DataFrame(lignes).T


def robustesse(rets, rf, fenetre, references=None):
    lignes = []
    for rebal, cout, borne in [(21,0,.4),(21,.001,.4),(63,.0005,.4),(21,.0005,.25),(21,.0005,.7)]:
        if rets.shape[1] * borne < 1:
            continue
        res = comparer(rets, rf, TEST, fenetre, references, rebal, cout, borne)
        for nom, r in res.items():
            lignes.append({'Stratégie':nom,'Rebalancement':rebal,'Coût pb':cout*10000,'Borne':borne,**r['perf']})
    return pd.DataFrame(lignes)


def ratio_vol(a, b):
    """Variation relative de volatilité de a par rapport à b."""
    return np.std(a, ddof=1) / np.std(b, ddof=1) - 1


def diff_sharpe(a, b):
    """Différence de Sharpe annualisé (a et b : rendements excédentaires journaliers)."""
    return (a.mean() / a.std(ddof=1) - b.mean() / b.std(ddof=1)) * np.sqrt(JOURS)


def ic_bootstrap(fonction, a, b, bloc=21, n_boot=2000):
    """
    Valeur et intervalle de confiance à 95 % d'une statistique calculée sur deux séries.
    Bootstrap stationnaire (Politis & Romano) : blocs de longueur aléatoire (moyenne 21 jours),
    pour conserver l'autocorrélation et les clusters de volatilité.
    """
    a, b = a.to_numpy(), b.to_numpy()
    bs = StationaryBootstrap(bloc, a, b, seed=42)
    ic = bs.conf_int(fonction, reps=n_boot, method="percentile", size=0.95)
    return fonction(a, b), ic[0, 0], ic[1, 0]


def comparaison_ic(resultats, rf):
    """Stratégie GARCH face à chaque référence : écart de volatilité et de Sharpe avec IC à 95 %."""
    def exces(nom):
        df = resultats[nom]["df"]
        return df["Rendement"] - rf.loc[df.index]

    lignes = {}
    for nom in resultats:
        if nom == STRAT:
            continue
        v, v_bas, v_haut = ic_bootstrap(ratio_vol, resultats[STRAT]["df"]["Rendement"], resultats[nom]["df"]["Rendement"])
        s, s_bas, s_haut = ic_bootstrap(diff_sharpe, exces(STRAT), exces(nom))
        lignes[nom] = {"Variation de vol.": v, "Vol. IC bas": v_bas, "Vol. IC haut": v_haut,
                       "Écart de Sharpe": s, "Sharpe IC bas": s_bas, "Sharpe IC haut": s_haut}
    return pd.DataFrame(lignes).T


def main_opti(rets, rf, references=None):
    print(f"Optimisation sur les tickers : {list(rets.columns)}")

    # 1. Entraînement (2014-2018)
    entrainement = comparer(rets, rf, TRAIN, 504, references)

    # 2. Validation (2019-2021) : choix de la fenêtre d'estimation
    validation = {f: comparer(rets, rf, VALID, f, references) for f in FENETRES}
    retenue = min(validation, key=lambda f: validation[f][STRAT]["perf"]["Volatilité"])

    # 3. Test final (2022 -> fin) : une seule fois, avec la fenêtre retenue
    test = comparer(rets, rf, TEST, retenue, references)

    return {"entrainement": entrainement, "validation": validation,
            "fenetre_retenue": retenue, "test": test}