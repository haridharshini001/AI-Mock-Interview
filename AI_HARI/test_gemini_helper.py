from gemini_helper import evaluate_programming_answer


def test_evaluate_programming_answer_returns_fallback_on_failure():
    result = evaluate_programming_answer("Reverse a string", "def reverse(s): return s[::-1]", "Python")
    assert result["overall_score"] == 0
    assert result["would_pass_interview"] is False
    assert isinstance(result["suggestions"], list)
