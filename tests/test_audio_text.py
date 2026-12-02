import numpy as np

from vital_generator.audio_text import evaluate_similarity_matrix


def test_similarity_metrics_reward_correct_audio_text_pairs() -> None:
    similarities = np.asarray([[0.9, 0.1], [0.2, 0.8]], dtype=np.float32)
    report = evaluate_similarity_matrix(similarities, [0, 1])
    assert report["top1_accuracy"] == 1.0
    assert report["positive_margins"] == 2
    assert report["mean_margin"] > 0
