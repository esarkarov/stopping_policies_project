from src.prompts import format_passages


def answer_enough_prompt(question: str, passages: list[dict], max_chars: int) -> str:
    return (
        "Answer the question using the passages below. Give a short answer of a few words "
        "with no explanation. If the passages are not enough, give your best guess. "
        "Also say whether the passages contain all the information needed to answer the question.\n\n"
        f"Question: {question}\n\n"
        f"Passages:\n{format_passages(passages, max_chars)}\n\n"
        "Reply in the form:\nAnswer: <short answer>\nEnough: <Yes or No>"
    )
