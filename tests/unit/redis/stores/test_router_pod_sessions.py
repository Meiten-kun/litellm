from typing import Final

from litellm.constants import KUBERNETES_POD_ATTEMPT_TTL_SECONDS, KUBERNETES_POD_SESSION_TTL_SECONDS
from litellm.redis.stores.router_pod_sessions import RouterPodSessionStore


def test_pod_pins_slide_and_retry_does_not_move_the_pin() -> None:
    now = 1.0
    store: Final = RouterPodSessionStore(lambda: now)
    pods: Final = ("a", "b", "c")
    assert store.reserve("pool", "session", pods, 0, "first").ip == "a"
    now += KUBERNETES_POD_SESSION_TTL_SECONDS / 2
    assert store.reserve("pool", "session", pods, 1, "retry").ip == "b"
    now += KUBERNETES_POD_SESSION_TTL_SECONDS / 2 + 1
    assert store.reserve("pool", "session", ("b", "a", "c"), 0, "followup").ip == "a"
    assert store.reserve("pool", "session", ("b", "c"), 0, "removed").ip == "c"


def test_abandoned_attempt_expires_even_if_the_pod_remains_busy() -> None:
    now = 1.0
    store: Final = RouterPodSessionStore(lambda: now)
    pods: Final = ("a", "b")
    crashed: Final = store.reserve("pool", None, ("a",), 0, "crashed")
    assert store.reserve("pool", "new", pods, 0, "other").ip == "b"
    now += KUBERNETES_POD_ATTEMPT_TTL_SECONDS - 1
    still_running: Final = store.reserve("pool", None, ("b",), 0, "still-running")
    now += 2
    assert store.reserve("pool", "after-expiry", pods, 0, "after-expiry").ip == "a"
    store.release(crashed)
    assert store.reserve("pool", "after-late-release", tuple(reversed(pods)), 0, "after-late-release").ip == "b"
    store.release(still_running)
