import torch
class Predictor:
 def __init__(self,bundle): self.b=bundle
 def _rank(self, triples, top_k=10):
  scores=self.b.model.score_hrt(torch.as_tensor(triples,device=self.b.model.device)).detach().cpu().reshape(-1).numpy()
  # PyKEEN models expose higher-is-better plausibility scores.
  order=scores.argsort()[::-1][:top_k]
  return [{'id':int(i),'label':self.b.id_to_entity[str(int(i))],'score':float(scores[i]),'rank':rank+1} for rank,i in enumerate(order)]
 def tail(self,h,r,k=10): return self._rank([[self.b.entity_to_id[h],self.b.relation_to_id[r],i] for i in range(len(self.b.entity_to_id))],k)
 def head(self,r,t,k=10): return self._rank([[i,self.b.relation_to_id[r],self.b.entity_to_id[t]] for i in range(len(self.b.entity_to_id))],k)
 def relation(self,h,t,k=10):
  scores=[]
  for label,r in self.b.relation_to_id.items(): scores.append((label,float(self.b.model.score_hrt(torch.tensor([[self.b.entity_to_id[h],r,self.b.entity_to_id[t]]],device=self.b.model.device)).detach().cpu().item())))
  return [{'label':x,'score':s,'rank':i+1} for i,(x,s) in enumerate(sorted(scores,key=lambda z:z[1],reverse=True)[:k])]
