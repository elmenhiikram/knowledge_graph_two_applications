from .prediction_service import Predictor
def discover(bundle, entity, k=30):
 p=Predictor(bundle); out=[]
 for relation in bundle.relation_to_id:
  for x in p.tail(entity,relation,1):
   out.append({'head':entity,'relation':relation,'tail':x['label'],'model':bundle.metadata.get('model_name','unknown'),'score':x['score'],'status':'candidate'})
 return sorted(out,key=lambda x:x['score'],reverse=True)[:k]
