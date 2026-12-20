import pandas as pd

from clean import clean_data
from down import download_data
from quant import comparaison_ic, main_opti
from econometrie import filtrer, rendements_log

from config import Tickers, Start, End, TRAIN_FIN, ALPHA, VIF_MAX

def pipeline():
    prix = clean_data(download_data(Tickers, Start, End))
    rets = rendements_log(prix)

    # le filtre n'utilise que la période d'entraînement (pas d'information du futur)
    admis = filtrer(prix.loc[:TRAIN_FIN], ALPHA, VIF_MAX)
    if len(admis) < 3:
        raise ValueError(f"Moins de 3 actifs retenus par le filtre : {admis}")

    # taux sans risque : bons du Trésor US 13 semaines (^IRX, en % annuel)
    irx = download_data(["^IRX"], Start, End).squeeze().dropna()
    rf = (irx / 100 / 252).reindex(rets.index).ffill().shift(1)

    if rf.loc["2014":].isna().any():
        raise ValueError("Taux sans risque manquant")
    resultats = main_opti(rets[admis], rf, rets)
    return prix, rets, admis, rf, resultats


def afficher(titre, resultats):
    tableau = pd.DataFrame({nom: r["perf"] for nom, r in resultats.items()}).T
    colonnes = ["Rendement annuel", "Volatilité", "Sharpe", "Max drawdown", "Turnover annuel"]
    print(f"\n{titre}\n{tableau[colonnes].round(3).to_string()}")



def main():
    print("--- Démarrage du pipeline d'analyse ---")
    prix, rets, admis, rf, res = pipeline()

    print(f"Actifs retenus : {admis}")
    afficher("Entraînement (2014-2018)", res["entrainement"])
    for f, resultats in res["validation"].items():
        afficher(f"Validation (2019-2021), fenêtre = {f}", resultats)
    print(f"\nFenêtre retenue : {res['fenetre_retenue']}")
    afficher("Test final (2022 -> fin)", res["test"])
    print("\nStratégie GARCH face aux références (test), IC à 95 % par bootstrap")
    print(comparaison_ic(res["test"], rf).round(3).to_string())


if __name__ == "__main__":
    main()