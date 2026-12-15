"""One ROS camera subscription and lazy immutable JPEG copy per received frame.

Consumers only enqueue; they must not perform disk I/O in these callbacks.
Each recorder still owns its admission gate, queues, writers and STOP drain.
"""

import threading
import time

from sensor_msgs.msg import CompressedImage


class CameraFrame:
    def __init__(self, message, received_ns, monotonic_ns):
        self.message = message
        self.received_ns = received_ns
        self.monotonic_ns = monotonic_ns
        self._bytes = None

    @property
    def data(self):
        # Fanout is synchronous for each frame, so the copy is performed once.
        if self._bytes is None:
            self._bytes = bytes(self.message.data)
        return self._bytes


class CameraSource:
    def __init__(self, node, callback_group=None):
        self._node = node
        self._callback_group = callback_group
        self._lock = threading.RLock()
        self._topics = {}

    def subscribe(self, topic, callback, qos):
        token = object()
        with self._lock:
            entry = self._topics.get(topic)
            if entry is None:
                entry = {'callbacks': {}, 'subscription': None, 'dispatch_lock': threading.Lock()}
                self._topics[topic] = entry
                try:
                    entry['subscription'] = self._node.create_subscription(
                        CompressedImage, topic,
                        lambda msg, e=entry: self._receive(e, msg), qos,
                        callback_group=self._callback_group)
                except Exception:
                    self._topics.pop(topic)
                    raise
            entry['callbacks'][token] = callback
        return topic, token

    def unsubscribe(self, handle):
        topic, token = handle
        with self._lock:
            entry = self._topics.get(topic)
            if entry is None:
                return
            entry['callbacks'].pop(token, None)
            if not entry['callbacks']:
                self._topics.pop(topic)
                self._node.destroy_subscription(entry['subscription'])

    def _receive(self, entry, message):
        monotonic_ns = time.monotonic_ns()
        received_ns = self._node.get_clock().now().nanoseconds
        # Reentrant ROS callbacks must not interleave fanout: both writers
        # must see the same order even when different executor threads deliver.
        with entry['dispatch_lock']:
            self._dispatch(entry, CameraFrame(message, received_ns, monotonic_ns))

    def _dispatch(self, entry, frame):
        with self._lock:
            callbacks = tuple(entry['callbacks'].values())
        error = None
        for callback in callbacks:
            try:
                callback(frame)
            except Exception as exc:
                # Still deliver to the other recorder, then surface the error
                # to the ROS executor instead of silently dropping a frame.
                error = error or exc
        if error is not None:
            raise error
