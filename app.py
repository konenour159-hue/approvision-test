"""
IvoireMat - Simulateur d'approvisionnement
Lancement : python -m streamlit run app.py

Deux pages :
  Simulateur  importer son historique, prévoir la demande, rejouer et décider (étape 1)
  Appro       ordres d'achat du matin et simulation 90 jours avec IA / sans IA (étapes 2 et 3)
"""

import streamlit as st

st.set_page_config(page_title="IvoireMat · Simulateur d'approvisionnement", layout="wide")
st.navigation([
    st.Page("simulateur.py", title="Simulateur", default=True),
    st.Page("page_appro.py", title="Appro", url_path="appro"),
]).run()
