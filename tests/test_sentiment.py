from src.data import LABELS, load
from src.train import VaderFeatures, vader_label


def test_dataset_loads_with_three_labels():
    df = load()
    assert len(df) > 3000
    assert set(df["label"]) == set(LABELS)
    assert df["text"].str.len().min() > 0


def test_vader_baseline_directions():
    assert vader_label("Profit improved strongly and the outlook is excellent") == "positive"
    assert vader_label("The company reported a terrible loss and layoffs") == "negative"


def test_vader_features_shape():
    X = VaderFeatures().fit_transform(["good", "bad", "the"])
    assert X.shape == (3, 4)
