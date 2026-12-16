from unittest import TestCase
from unittest.mock import Mock

from infrastructure.transformers_engine.device_lock import (
    DEVICE_LOCK_TIMEOUT_SECONDS,
    acquire_device_lock,
)


class DeviceLockTimeout(TestCase):
    def test_waits_for_the_device_lock_for_nearly_four_minutes(self):
        lock = Mock()
        lock.acquire.return_value = False

        self.assertFalse(acquire_device_lock(lock))

        lock.acquire.assert_called_once_with(timeout=DEVICE_LOCK_TIMEOUT_SECONDS)
        self.assertEqual(DEVICE_LOCK_TIMEOUT_SECONDS, 230)

