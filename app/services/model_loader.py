"""Load the files exported by the Kaggle training notebooks."""
import json
from pathlib import Path

import numpy as np
import torch


class ArtifactBundle:
    def __init__(self, path):
        self.path = Path(path)
        mapping_files = [
            "entity_to_id.json",
            "relation_to_id.json",
            "id_to_entity.json",
            "id_to_relation.json",
        ]
        missing = [name for name in mapping_files if not (self.path / name).is_file()]
        model_file = self.path / "pykeen_pipeline" / "trained_model.pkl"
        if not model_file.is_file():
            missing.append("pykeen_pipeline/trained_model.pkl")
        if missing:
            raise FileNotFoundError(
                "Artefacts manquants : " + ", ".join(missing) +
                ". Exécutez le notebook Kaggle puis copiez le contenu exporté dans artifacts/transe ou artifacts/rotate."
            )

        # This is the full PyKEEN model saved by PipelineResult.save_to_directory().
        # Only load model files produced by your own trusted Kaggle run.
        self.model = torch.load(model_file, map_location="cpu", weights_only=False)
        for filename in mapping_files:
            key = filename.removesuffix(".json")
            setattr(self, key, json.loads((self.path / filename).read_text(encoding="utf-8")))

        # The current Kaggle export may not have a root metadata.json; use an
        # exported PyKEEN metadata file if present, then infer only the model
        # family from the artifact folder name. Do not invent hyperparameters.
        metadata_file = self.path / "metadata.json"
        if not metadata_file.is_file():
            metadata_file = self.path / "pykeen_pipeline" / "metadata.json"
        self.metadata = json.loads(metadata_file.read_text(encoding="utf-8")) if metadata_file.is_file() else {}
        self.metadata.setdefault("model_name", self.path.name.capitalize())

        embeddings_file = self.path / "entity_embeddings.npy"
        self.entity_embeddings = np.load(embeddings_file) if embeddings_file.is_file() else None

        if len(self.entity_to_id) != len(self.id_to_entity):
            raise ValueError("Incohérence entre entity_to_id et id_to_entity.")
        if len(self.relation_to_id) != len(self.id_to_relation):
            raise ValueError("Incohérence entre relation_to_id et id_to_relation.")

    def score(self, head, relation, tail):
        triple = torch.tensor(
            [[self.entity_to_id[head], self.relation_to_id[relation], self.entity_to_id[tail]]],
            dtype=torch.long,
            device=self.model.device,
        )
        return float(self.model.score_hrt(triple).detach().cpu().item())
