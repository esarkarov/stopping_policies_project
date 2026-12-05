def _call(prompt: int, completion: int, cached: bool = False) -> dict:
    return {"prompt_tokens": prompt, "completion_tokens": completion, "seconds": 1.0, "cached": cached}


def make_shared_traj(drafts, p1=None, parse_ok=None, answer="Paris", gold=("g1", "g2"), retrieved=None, qid="q1"):
    n = len(drafts)
    p1 = p1 or [False] * n
    parse_ok = parse_ok or [True] * n
    retrieved = retrieved or [[f"x{i}a", f"x{i}b"] for i in range(n)]
    steps = [
        {
            "step": i + 1,
            "query": f"query {i}",
            "retrieved": [{"pid": pid, "title": pid, "score": 1.0} for pid in retrieved[i]],
            "draft_answer": drafts[i],
            "draft_raw": f"Answer: {drafts[i]}\nEnough: {'Yes' if p1[i] else 'No'}",
            "p1_enough": p1[i],
            "p1_parse_ok": parse_ok[i],
            "calls": {"query": _call(10, 1), "answer_enough": _call(25, 2)},
        }
        for i in range(n)
    ]
    return {
        "id": qid,
        "dataset": "hotpotqa",
        "question": "Q?",
        "answer": answer,
        "answer_aliases": [],
        "gold_pids": list(gold),
        "steps": steps,
    }
