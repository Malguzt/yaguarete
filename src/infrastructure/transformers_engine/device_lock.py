from typing import Protocol


DEVICE_LOCK_TIMEOUT_SECONDS = 230


class DeviceLock(Protocol):
    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool: ...


def acquire_device_lock(lock: DeviceLock) -> bool:
    return lock.acquire(timeout=DEVICE_LOCK_TIMEOUT_SECONDS)
