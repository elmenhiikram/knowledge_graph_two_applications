import streamlit as st
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from services.dataset_service import load_dataset,dataset_stats
st.title('Tableau de bord')
try:
 ds=load_dataset(); st.write(dataset_stats(ds)); st.caption('FB15k-237 · partitions officielles chargées via PyKEEN')
except Exception as e: st.error(str(e))
