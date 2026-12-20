import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from main import pipeline
from config import ALPHA, TRAIN_FIN, REBAL, BORNE_MAX, COUT, TRAIN, VALID, TEST
import econometrie as eco
import quant

st.set_page_config(page_title='Recherche quantitative | Risque multi-actifs', layout='wide')

NOMS = {quant.STRAT:'GARCH-CCC', quant.EMPIRIQUE:'Empirique', quant.EWMA:'EWMA', quant.LW:'Ledoit-Wolf'}
COULEURS = {'GARCH-CCC':'#176B87','Empirique':'#64748B','EWMA':'#B77932','Ledoit-Wolf':'#7865A5','1/N':'#25856B','SPY':'#A94E55','60/40 SPY/IEF':'#82949D'}
CLASSES = {'SPY':'Actions','EFA':'Actions','EEM':'Actions','IEF':'Obligations','TIP':'Obligations','LQD':'Obligations','HYG':'Obligations','GLD':'Or','DBC':'Matières premières','VNQ':'Immobilier'}
INDICATEURS = ['Rendement annuel','Volatilité','Sharpe','Max drawdown','Turnover annuel']

@st.cache_data(show_spinner='Calcul des portefeuilles et du backtest…')
def charger():
    return pipeline()

@st.cache_data(show_spinner='Calcul des intervalles de confiance…')
def intervalles(resultats, rf):
    return quant.comparaison_ic(resultats, rf)

def tableau(df, fmt='{:.2%}'):
    st.dataframe(df.style.format(fmt, na_rep='—'), use_container_width=True, height=min(540, 38+35*len(df)))

def graphique(fig, hauteur=340):
    fig.update_layout(height=hauteur, margin=dict(l=12,r=12,t=45,b=15), legend=dict(orientation='h', y=-.22), font=dict(size=12))
    st.plotly_chart(fig, use_container_width=True)

def performances(resultats):
    return pd.DataFrame({NOMS.get(n,n):r['perf'] for n,r in resultats.items()}).T[INDICATEURS]

def allocations(resultats, mode='dernier'):
    valeurs = {}
    for nom in quant.MODELES:
        h = resultats[nom]['poids']
        valeurs[NOMS[nom]] = h.iloc[-1] if mode=='dernier' else h.mean()
    return pd.DataFrame(valeurs).reindex(prix.columns, fill_value=0).fillna(0)

def poids_tableau(p):
    t = p.copy()
    t.loc['Total'] = p.sum()
    t.index.name = 'ETF'
    tableau(t)

try:
    prix, rets, admis, rf, res = charger()
except Exception as exc:
    st.error(f'Le pipeline a échoué : {exc}')
    st.stop()

test = res['test']
perf = performances(test)
fenetre = res['fenetre_retenue']
g, n = perf.loc['GARCH-CCC'], perf.loc['1/N']
delta = g['Volatilité']/n['Volatilité']-1
meilleur = perf.loc[list(NOMS.values()),'Volatilité'].idxmin()
dates = test[quant.STRAT]['df'].index

st.title('Modélisation quantitative du risque')
st.caption(f'Allocation multi-actifs • {len(admis)} ETF retenus • Test du {dates[0]:%d/%m/%Y} au {dates[-1]:%d/%m/%Y}')
st.markdown('**Question de recherche :** la modélisation conditionnelle de la covariance améliore-t-elle la réduction du risque hors échantillon ?')
st.sidebar.header('Protocole de recherche')
st.sidebar.write(f'Fenêtre retenue : **{fenetre} séances**')
st.sidebar.write(f'Rebalancement : {REBAL} séances')
st.sidebar.write(f'Plafond individuel : {BORNE_MAX:.0%}')
st.sidebar.write(f'Coût : {COUT*10000:.0f} pb par unité de turnover')
st.sidebar.caption('Paramètres fixes — aucun réglage interactif du backtest.')

synthese, econometrie, optimisation, backtest, conclusion = st.tabs(['01 · Synthèse','02 · Économétrie','03 · Optimisation','04 · Backtesting','05 · Conclusion'])

with synthese:
    a,b,c,d = st.columns(4)
    a.metric('Volatilité GARCH', f'{g["Volatilité"]:.2%}')
    b.metric('Volatilité 1/N', f'{n["Volatilité"]:.2%}')
    c.metric('Écart relatif GARCH / 1/N', f'{delta:+.1%}')
    d.metric('Fenêtre retenue', f'{fenetre} j')
    st.subheader('Le risque au cœur de la comparaison')
    p = perf.sort_values('Volatilité').rename_axis('Stratégie').reset_index()
    fig = px.bar(p, x='Volatilité', y='Stratégie', orientation='h', color='Stratégie', color_discrete_map=COULEURS, text_auto='.2%')
    fig.update_layout(showlegend=False, yaxis=dict(autorange='reversed'), xaxis_tickformat='.0%')
    graphique(fig)
    st.write(f'Parmi les quatre modèles optimisés, **{meilleur}** présente la volatilité réalisée la plus faible sur le test. Ce classement descriptif ne prouve pas une supériorité statistique.')
    st.write(f'Le rendement annualisé du GARCH est de {g["Rendement annuel"]:.2%}, contre {n["Rendement annuel"]:.2%} pour le 1/N. La réduction du risque doit être appréciée avec ce compromis.')
    st.subheader('Protocole temporel')
    st.dataframe(pd.DataFrame({'Période':['2014–2018','2019–2021',f'2022–{dates[-1].year}'],'Rôle':['Exploration et diagnostics','Choix de la fenêtre','Évaluation hors échantillon historique']}), hide_index=True, use_container_width=True)
    st.caption('Historique antérieur à 2014 utilisé pour initialiser les estimations. La période exploratoire utilise un filtre fixé fin 2018.')

with econometrie:
    st.subheader('Univers et propriétés statistiques')
    train = rets.loc[:TRAIN_FIN]
    adf = eco.test_adf(train, ALPHA)
    jb = eco.test_normalite(train, ALPHA)
    arch = eco.test_arch(train, ALPHA)
    diag = pd.DataFrame({'Classe':pd.Series(CLASSES), 'ADF (p)':adf.p_valeur,'JB (p)':jb.p_valeur,'ARCH-LM (p)':arch.p_valeur}).reindex(train.columns)
    diag['Retenu'] = ['Oui' if t in admis else 'Non' for t in diag.index]
    tableau(diag, {'ADF (p)':'{:.3g}','JB (p)':'{:.3g}','ARCH-LM (p)':'{:.3g}'})
    st.caption(f'Tests sur les rendements log jusqu’au {TRAIN_FIN} ; seuil {ALPHA:.0%}.')
    a,b,c = st.columns(3)
    a.metric('Racine unitaire rejetée', f'{adf.stationnaire.sum()}/{len(train.columns)}')
    b.metric('Normalité rejetée', f'{(~jb.normal).sum()}/{len(train.columns)}')
    c.metric('Effet ARCH détecté', f'{arch.effet_arch.sum()}/{len(train.columns)}')
    st.write('ADF : vérifie la présence d’une racine unitaire. Jarque-Bera : teste la normalité. ARCH-LM : détecte une dépendance dans les variances, motivant une modélisation conditionnelle.')
    st.subheader('Évolution des ETF — base 100')
    graphique(px.line(100*prix/prix.iloc[0], labels={'value':'Indice','variable':'ETF'}), 390)

with optimisation:
    st.subheader('Quatre estimateurs, une même fonction objectif')
    st.dataframe(pd.DataFrame({'Modèle':list(NOMS.values()),'Principe':['Volatilités GARCH et corrélations constantes','Covariance historique','Pondération accrue des observations récentes','Régularisation de la covariance']}), hide_index=True, use_container_width=True)
    st.latex(r'\min_w w^\top\Sigma w\quad \text{s.c.}\quad \sum_i w_i=1,\quad 0\leq w_i\leq '+str(BORNE_MAX))
    st.subheader('Sélection de la fenêtre en validation')
    v = pd.DataFrame({f:performances(r).loc[list(NOMS.values()),'Volatilité'] for f,r in sorted(res['validation'].items())}).T
    v.index.name = 'Séances'
    tableau(v)
    st.caption(f'Critère fixé : volatilité réalisée minimale du GARCH en validation. Fenêtre commune retenue : {fenetre} séances.')
    with st.expander('Allocations des trois fenêtres — validation', expanded=True):
        for f,r in sorted(res['validation'].items()):
            st.markdown(f'**{f} séances — dernier rebalancement du {r[quant.STRAT]["poids"].index[-1]:%d/%m/%Y}**')
            poids_tableau(allocations(r))
        st.caption('Comparaison des poids cibles à la dernière date de validation, et non sur la période de test.')
    st.subheader('Allocation finale hors échantillon')
    p = allocations(test)
    st.caption(f'Dernier rebalancement : {test[quant.STRAT]["poids"].index[-1]:%d/%m/%Y}.')
    a,b = st.columns([1,1.3])
    with a: poids_tableau(p)
    with b:
        fig = px.bar(p.T, barmode='stack', labels={'index':'Modèle','value':'Poids','variable':'ETF'})
        fig.update_yaxes(tickformat='.0%', range=[0,1])
        graphique(fig, 400)
    classes = p.groupby(pd.Series(CLASSES).reindex(p.index).fillna('Autres')).sum()
    st.markdown('**Exposition par classe d’actifs**')
    tableau(classes)
    st.caption('Le plafond individuel limite la concentration par ETF, mais pas par classe d’actifs. Les poids peuvent dériver entre rebalancements.')
    with st.expander('Poids moyens et évolution historique'):
        poids_tableau(allocations(test,'moyen'))
        st.caption('Moyennes des poids cibles aux dates de rebalancement.')
        for nom in quant.MODELES:
            fig = px.area(test[nom]['poids'], title=NOMS[nom], labels={'value':'Poids','variable':'ETF'})
            fig.update_yaxes(tickformat='.0%', range=[0,1])
            graphique(fig, 300)

with backtest:
    st.subheader('Performances nettes des coûts de transaction')
    tableau(perf, {c:'{:.2f}' if c=='Sharpe' else '{:.2%}' for c in INDICATEURS})
    st.caption('Rendement et volatilité annualisés ; drawdown maximal ; turnover annualisé (achats et ventes).')
    valeurs = pd.DataFrame({NOMS.get(nom,nom):r['df']['Valeur_Portefeuille'] for nom,r in test.items()})
    graphique(px.line(valeurs, title='Valeur cumulée des portefeuilles — base 100', color_discrete_map=COULEURS, labels={'variable':'Stratégie','value':'Valeur'}), 420)
    a,b = st.columns(2)
    with a:
        p = perf.rename_axis('Stratégie').reset_index()
        fig = px.scatter(p,x='Volatilité',y='Rendement annuel',color='Stratégie',color_discrete_map=COULEURS,title='Compromis rendement–risque',hover_name='Stratégie')
        fig.update_traces(marker=dict(size=11)); fig.update_xaxes(tickformat='.0%'); fig.update_yaxes(tickformat='.0%')
        graphique(fig, 380)
    with b:
        fig = px.bar(p,x='Stratégie',y='Turnover annuel',color='Stratégie',color_discrete_map=COULEURS,title='Stabilité des allocations')
        fig.update_layout(showlegend=False); fig.update_yaxes(tickformat='.0%'); fig.update_xaxes(tickangle=-35)
        graphique(fig, 380)
    st.write(f'Turnover GARCH : {g["Turnover annuel"]:.1%} ; empirique : {perf.loc["Empirique","Turnover annuel"]:.1%}. Une allocation dynamique peut générer davantage de transactions.')

with conclusion:
    st.subheader('Validation statistique — bootstrap stationnaire')
    ic = intervalles(test, rf).rename(index=NOMS)
    t = ic[['Variation de vol.','Vol. IC bas','Vol. IC haut']].copy()
    t['Significatif à 5 %'] = ['Oui' if l>0 or h<0 else 'Non' for l,h in zip(t['Vol. IC bas'],t['Vol. IC haut'])]
    tableau(t, {c:'{:+.2%}' for c in t.columns[:3]})
    x = t['Variation de vol.']
    fig = go.Figure(go.Scatter(x=x,y=t.index,mode='markers',marker=dict(size=9,color='#176B87'),error_x=dict(type='data',symmetric=False,array=t['Vol. IC haut']-x,arrayminus=x-t['Vol. IC bas'])))
    fig.add_vline(x=0,line_dash='dash',line_color='gray'); fig.update_xaxes(tickformat='.0%',title='Variation relative de volatilité du GARCH')
    graphique(fig, 330)
    st.caption('IC à 95 % par comparaison, sans correction pour comparaisons multiples. Une valeur négative favorise le GARCH ; un intervalle contenant zéro ne démontre pas de différence.')
    e = t.loc['Empirique']
    st.write('**GARCH contre empirique :** '+('différence significative au seuil de 5 %.' if e['Significatif à 5 %']=='Oui' else 'aucune différence significative démontrée.'))
    st.write(f'**Risque et rendement :** volatilité GARCH {g["Volatilité"]:.2%} contre {n["Volatilité"]:.2%} pour 1/N ; Sharpe respectifs {g["Sharpe"]:.2f} et {n["Sharpe"]:.2f}.')
    st.subheader('Limites de l’étude')
    st.markdown('- Univers choisi rétrospectivement et période historique unique.\n- Corrélations constantes dans chaque estimation GARCH-CCC.\n- Concentration possible sur une classe d’actifs.\n- Coûts simplifiés ; le test a déjà été observé et ne constitue pas une nouvelle validation indépendante.')
    st.caption(f'Replis GARCH vers la covariance empirique sur le test : {len(test[quant.STRAT]["df"].attrs.get("incidents", []))}.')
