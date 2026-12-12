from eval_retrieval import run_retrieval_eval
from eval_answers import run_answer_eval


def test_retrieval():
    hit_rate, mrr = run_retrieval_eval()
    assert hit_rate >= 0.8


def test_answers():
    correctness, groundedness = run_answer_eval()
    assert correctness >= 4
    assert groundedness >= 4
