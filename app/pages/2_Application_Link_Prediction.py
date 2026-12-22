import streamlit as st,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from services.model_loader import ArtifactBundle
from services.prediction_service import Predictor
st.title('Application 1 · Link Prediction')
name=st.selectbox('Modèle',['TransE','RotatE']); path=Path(__file__).resolve().parents[2]/'artifacts'/name.lower()
try:
 b=ArtifactBundle(path); p=Predictor(b); mode=st.radio('Élément manquant',['Queue','Tête','Relation'],horizontal=True); entities=list(b.entity_to_id); relations=list(b.relation_to_id)
 h=st.selectbox('Tête',entities); r=st.selectbox('Relation',relations); t=st.selectbox('Queue',entities); k=st.slider('Top K',1,50,10)
 if st.button('Classer les candidats'):
  result=p.tail(h,r,k) if mode=='Queue' else p.head(r,t,k) if mode=='Tête' else p.relation(h,t,k)
  st.dataframe(result,use_container_width=True); st.caption('Score brut du modèle, pas une probabilité. PyKEEN score_hrt ; ordre décroissant.')
except Exception as e: st.warning(str(e))
