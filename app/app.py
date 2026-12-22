import streamlit as st
st.set_page_config(page_title='FB15k-237 | KGE',layout='wide')
st.title('Knowledge Graph Embeddings · FB15k-237')
st.markdown('Deux parcours : **Link Prediction** pour compléter une requête, et **Graph Completion** pour explorer, examiner et valider des suggestions.')
st.info('Les notebooks Kaggle entraînent TransE et RotatE sur les partitions officielles. Les métriques et inférences apparaissent après copie des artefacts dans artifacts/. Aucun résultat expérimental n’est prérempli.')
