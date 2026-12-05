from src.policies import FIXED_BUDGETS, p1_signal, p2_signal, stop_p1, stop_p2, stop_step

SHARED_ADAPTIVE = ("P1S", "P2")
SHARED_POLICIES = (*(f"P0_k{k}" for k in FIXED_BUDGETS), *SHARED_ADAPTIVE, "Oracle")
SHARED_STOP_FUNCTIONS = {"P1S": stop_p1, "P2": stop_p2}
SHARED_SIGNALS = {"P1S": lambda steps, i: p1_signal(steps[i]), "P2": p2_signal}


def _check(policy: str) -> None:
    if policy not in SHARED_POLICIES:
        raise ValueError(f"unknown shared-call policy {policy}")


def shared_stop_step(policy: str, traj: dict, correct_by_step: list[bool], f1_by_step: list[float]) -> int:
    _check(policy)
    if policy == "P1S":
        return stop_p1(traj)
    return stop_step(policy, traj, correct_by_step, f1_by_step)


def shared_policy_cost(policy: str, traj: dict, stop: int) -> dict:
    _check(policy)
    steps = traj["steps"][:stop]
    needed = []
    for step in steps:
        needed.append(step["calls"]["query"])
        if "query_retry" in step["calls"]:
            needed.append(step["calls"]["query_retry"])
    answered = steps if policy in SHARED_ADAPTIVE else steps[-1:]
    needed += [step["calls"]["answer_enough"] for step in answered]
    return {
        "calls": len(needed),
        "tokens": sum(call["prompt_tokens"] + call["completion_tokens"] for call in needed),
    }


def plain_calls(policy: str, stop: int) -> int:
    _check(policy)
    if policy == "P1S":
        return 0
    return stop if policy == "P2" else 1
