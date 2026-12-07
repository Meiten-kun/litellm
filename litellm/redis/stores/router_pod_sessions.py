from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Protocol, runtime_checkable

from pydantic import TypeAdapter

from litellm._logging import verbose_router_logger
from litellm.constants import KUBERNETES_POD_ATTEMPT_TTL_SECONDS, KUBERNETES_POD_SESSION_TTL_SECONDS
from litellm.litellm_core_utils.attempt_settlement import release_in_background, released
from litellm.litellm_core_utils.attribute_shapes import require_attributes

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from litellm.caching.redis_cache import RedisCache


_RESERVE: Final = """
local session, retry, id, pin_ttl, lease_ttl = unpack(ARGV)
retry, pin_ttl, lease_ttl = tonumber(retry), tonumber(pin_ttl), tonumber(lease_ttl)
local clock = redis.call('TIME')
local now = tonumber(clock[1]) + tonumber(clock[2]) / 1000000
local best, least, pinned = 2, nil, nil
local pin = session == '1' and redis.call('GET', KEYS[1]) or false
for i = 2, #KEYS do
    redis.call('ZREMRANGEBYSCORE', KEYS[i], '-inf', now)
    local count = redis.call('ZCARD', KEYS[i])
    if least == nil or count < least then best, least = i, count end
    if KEYS[i] == pin then pinned = i end
end
local selected = 2
if session == '1' then
    pinned = pinned or best
    redis.call('SET', KEYS[1], KEYS[pinned], 'EX', pin_ttl)
    selected = pinned
    if retry > 0 then
        local alternate = retry % (#KEYS - 1)
        if alternate > 0 then
            selected = alternate + 1
            if selected >= pinned then selected = selected + 1 end
        end
    end
end
redis.call('ZADD', KEYS[selected], now + lease_ttl, id)
redis.call('EXPIRE', KEYS[selected], lease_ttl)
return selected - 2
"""

_RELEASE: Final = "return redis.call('ZREM', KEYS[1], ARGV[1])"
_SCRIPT_RESULT: Final = TypeAdapter(int)


@runtime_checkable
class _SyncRedis(Protocol):
    def eval(self, script: str, numkeys: int, *args: str | int) -> object: ...


class _SyncRedisCache(Protocol):
    @property
    def redis_client(self) -> object: ...


def _sync_eval(redis: RedisCache, script: str, keys: Sequence[str], args: Sequence[str | int]) -> int:
    client: Final = require_attributes(redis, _SyncRedisCache, "redis_client").redis_client
    if not isinstance(client, _SyncRedis):
        raise TypeError("Redis client does not support scripts")
    return _SCRIPT_RESULT.validate_python(
        client.eval(script, len(keys), *(redis.check_and_fix_namespace(key) for key in keys), *args), strict=True
    )


@dataclass(frozen=True, slots=True)
class PodReservation:
    ip: str
    key: str
    attempt: str
    redis: RedisCache | None


class PodAttemptLease:
    def __init__(self, store: RouterPodSessionStore, reservation: PodReservation) -> None:
        self._store: Final = store
        self._reservation: Final = reservation
        self.transferred = False
        self._closing: asyncio.Task[None] | None = None
        self._closed = False

    def transfer(self) -> None:
        self.transferred = True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._store.release(self._reservation)
        except Exception as error:  # noqa: BLE001  # an expiring reservation outlives a failed release
            verbose_router_logger.warning("Kubernetes pod reservation release failed: %s", type(error).__name__)

    async def aclose(self) -> None:
        if self._closing is None:
            self._closing = release_in_background(self._store.async_release(self._reservation))
        await released((self._closing,))


class RouterPodSessionStore:
    def __init__(self, clock: Callable[[], float] = monotonic) -> None:
        self._clock: Final = clock
        self._lock: Final = Lock()
        self._pins: Mapping[str, tuple[str, float]] = MappingProxyType({})
        self._leases: Mapping[str, tuple[str, float]] = MappingProxyType({})

    @staticmethod
    def _keys(pool: str, session: str | None, ips: Sequence[str]) -> tuple[str, ...]:
        scope: Final = hashlib.sha256(pool.encode()).hexdigest()
        session_hash: Final = hashlib.sha256((session or "").encode()).hexdigest()
        prefix: Final = f"router_pod:{{{scope}}}"
        return (f"{prefix}:pin:{session_hash}", *(f"{prefix}:pod:{ip}" for ip in ips))

    @staticmethod
    def _args(session: str | None, retry: int, attempt: str) -> tuple[int | str, ...]:
        return (
            int(session is not None),
            retry,
            attempt,
            KUBERNETES_POD_SESSION_TTL_SECONDS,
            KUBERNETES_POD_ATTEMPT_TTL_SECONDS,
        )

    @staticmethod
    def _reservation(
        index: object, ips: Sequence[str], keys: Sequence[str], attempt: str, redis: RedisCache | None
    ) -> PodReservation:
        if not isinstance(index, int) or not 0 <= index < len(ips):
            raise ValueError("Invalid Kubernetes pod reservation result")
        return PodReservation(ips[index], keys[index + 1], attempt, redis)

    def reserve(
        self,
        pool: str,
        session: str | None,
        ips: tuple[str, ...],
        retry: int,
        attempt: str,
        redis: RedisCache | None = None,
    ) -> PodReservation:
        keys: Final = self._keys(pool, session, ips)
        if redis is None:
            return self._reserve_local(keys, ips, session, retry, attempt)
        index: Final = _sync_eval(redis, _RESERVE, keys, self._args(session, retry, attempt))
        return self._reservation(index, ips, keys, attempt, redis)

    async def async_reserve(
        self,
        pool: str,
        session: str | None,
        ips: tuple[str, ...],
        retry: int,
        attempt: str,
        redis: RedisCache | None = None,
    ) -> PodReservation:
        keys: Final = self._keys(pool, session, ips)
        if redis is None:
            return self._reserve_local(keys, ips, session, retry, attempt)
        index: Final = await redis.async_register_script(_RESERVE)(keys, self._args(session, retry, attempt))
        return self._reservation(index, ips, keys, attempt, redis)

    def _reserve_local(
        self, keys: tuple[str, ...], ips: tuple[str, ...], session: str | None, retry: int, attempt: str
    ) -> PodReservation:
        pin_key, *pods = keys
        with self._lock:
            now: Final = self._clock()
            pins: Final = {key: value for key, value in self._pins.items() if value[1] > now}
            leases: Final = {key: value for key, value in self._leases.items() if value[1] > now}
            pinned: Final = pins.get(pin_key, ("", 0))[0]
            primary: Final = (
                pods[0]
                if session is None
                else pinned
                if pinned in pods
                else min(pods, key=lambda pod: sum(value[0] == pod for value in leases.values()))
            )
            ranked: Final = (primary, *(pod for pod in pods if pod != primary))
            selected: Final = ranked[retry % len(pods)] if session is not None else primary
            self._pins = MappingProxyType(
                pins if session is None else {**pins, pin_key: (primary, now + KUBERNETES_POD_SESSION_TTL_SECONDS)}
            )
            self._leases = MappingProxyType({**leases, attempt: (selected, now + KUBERNETES_POD_ATTEMPT_TTL_SECONDS)})
            return self._reservation(pods.index(selected), ips, keys, attempt, None)

    def release(self, reservation: PodReservation) -> None:
        redis: Final = reservation.redis
        if redis is None:
            with self._lock:
                self._leases = MappingProxyType(
                    {key: value for key, value in self._leases.items() if key != reservation.attempt}
                )
            return
        _ = _sync_eval(redis, _RELEASE, (reservation.key,), (reservation.attempt,))

    async def async_release(self, reservation: PodReservation) -> None:
        redis: Final = reservation.redis
        if redis is None:
            self.release(reservation)
            return
        _ = await redis.async_register_script(_RELEASE)((reservation.key,), (reservation.attempt,))
