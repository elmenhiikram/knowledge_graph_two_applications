import sys
from pathlib import Path
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from services.model_loader import ArtifactBundle
from services.prediction_service import Predictor

st.title("Application 2 · Question Answering sur le graphe")
st.write(
    "Posez une question structurée sur une entité et une relation de FB15k-237. "
    "Le modèle classe les entités candidates et affiche les réponses les plus plausibles."
)
st.info(
    "Cette version répond à des questions sous forme entité + relation. "
    "Elle ne convertit pas encore une phrase libre en français en requête du graphe."
)

model_names = ["TransE", "RotatE"]
selected_models = st.multiselect("Modèles à comparer", model_names, default=["TransE"])
if not selected_models:
    st.warning("Sélectionnez au moins un modèle.")
    st.stop()

primary_path = Path(__file__).resolve().parents[2] / "artifacts" / selected_models[0].lower()
try:
    primary = ArtifactBundle(primary_path)
except Exception as exc:
    st.warning(str(exc))
    st.stop()

entity_labels = list(primary.entity_to_id)
relation_labels = list(primary.relation_to_id)
question_type = st.radio(
    "Quel type de réponse cherchez-vous ?",
    ["Trouver une entité liée à une entité et une relation", "Trouver une entité liée à une relation et une entité"],
    help="Ces deux formats correspondent à la queue manquante et à la tête manquante du triplet.",
)
with st.form("kgqa_query"):
    if question_type.startswith("Trouver une entité liée à une entité"):
        entity = st.selectbox("Entité connue", entity_labels, key="qa_head")
        relation = st.selectbox("Relation demandée", relation_labels, key="qa_relation_tail")
        question_text = f"Quelles entités sont liées à « {entity} » par la relation « {relation} » ?"
        st.markdown(f"**Question :** {question_text}")
        submitted = st.form_submit_button("Chercher les réponses")
        direction = "tail"
    else:
        relation = st.selectbox("Relation demandée", relation_labels, key="qa_relation_head")
        entity = st.selectbox("Entité connue", entity_labels, key="qa_tail")
        question_text = f"Quelles entités sont liées à « {entity} » par la relation « {relation} » ?"
        st.markdown(f"**Question :** Qui/quoi est relié à « {entity} » par « {relation} » ?")
        submitted = st.form_submit_button("Chercher les réponses")
        direction = "head"
    top_k = st.slider("Nombre de réponses à afficher", 1, 20, 5)

if submitted:
    answers_by_model = []
    for model_name in selected_models:
        artifact_path = Path(__file__).resolve().parents[2] / "artifacts" / model_name.lower()
        try:
            bundle = ArtifactBundle(artifact_path)
            predictor = Predictor(bundle)
            answers = predictor.tail(entity, relation, top_k) if direction == "tail" else predictor.head(relation, entity, top_k)
            answers_by_model.append((model_name, answers))
        except Exception as exc:
            st.error(f"{model_name} : {exc}")
    for model_name, answers in answers_by_model:
        st.subheader(f"Réponses proposées par {model_name}")
        st.dataframe(answers, use_container_width=True, hide_index=True)
    st.caption("Les réponses sont classées par score brut du modèle, pas par probabilité. Une suggestion doit être vérifiée avant d’être considérée comme un fait.")
