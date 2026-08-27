from src.rag.scope import out_of_scope_reason


def test_scope_guard_rejects_live_and_missing_input_questions() -> None:
    assert out_of_scope_reason("What is the tomato price today?") is not None
    assert out_of_scope_reason("What are the exact NPK values in my field?") is not None
    assert out_of_scope_reason("Diagnose the disease in this photograph") is not None


def test_scope_guard_keeps_static_agricultural_questions() -> None:
    assert out_of_scope_reason("How should rice be irrigated after transplanting?") is None
