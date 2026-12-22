from pykeen.datasets import FB15k237
EXPECTED={'entities':14505,'relations':237,'train':272115,'validation':17526,'test':20438}
def load_dataset(): return FB15k237()
def dataset_stats(ds):
 return {'entities':ds.num_entities,'relations':ds.num_relations,'train':ds.training.num_triples,'validation':ds.validation.num_triples,'test':ds.testing.num_triples}
def validate_stats(ds):
 actual=dataset_stats(ds)
 if actual != EXPECTED: raise ValueError(f'FB15k-237 statistics mismatch: {actual}')
 return actual
