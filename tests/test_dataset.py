from app.services.dataset_service import EXPECTED, dataset_stats

def test_expected_fb15k237_statistics_constant():
    assert EXPECTED == {"entities": 14505, "relations": 237, "train": 272115, "validation": 17526, "test": 20438}

def test_dataset_stats_shape():
    class Part:
        def __init__(self, n): self.num_triples=n
    class Dataset:
        num_entities=14505; num_relations=237
        training=Part(272115); validation=Part(17526); testing=Part(20438)
    assert dataset_stats(Dataset()) == EXPECTED
