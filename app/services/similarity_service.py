import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
def nearest(bundle, entity, k=10):
 if bundle.entity_embeddings is None: raise RuntimeError('entity_embeddings.npy absent')
 q=bundle.entity_embeddings[bundle.entity_to_id[entity]].reshape(1,-1)
 sims=cosine_similarity(q,bundle.entity_embeddings)[0]; sims[bundle.entity_to_id[entity]]=-2
 ix=np.argsort(sims)[::-1][:k]
 return [{'entity':bundle.id_to_entity[str(int(i))],'cosine':float(sims[i]),'rank':n+1} for n,i in enumerate(ix)]
