"""A one-frame mailbox shared by capture, inference and preview."""

import threading


class LatestFrames:
    def __init__(self):
        self.condition = threading.Condition()
        self.latest = None
        self.done = False
        self.cancelled = False
        self.error = None

    def put(self, packet):
        with self.condition:
            if not self.done:
                self.latest = packet
                self.condition.notify_all()

    def close(self, error=None, cancel=False):
        with self.condition:
            self.done = True
            self.cancelled |= cancel
            if error is not None:
                self.error = error
            self.condition.notify_all()

    def frames(self):
        previous = -1
        while True:
            with self.condition:
                self.condition.wait_for(
                    lambda: self.done or (self.latest is not None and self.latest[0] != previous))
                packet, done, cancelled = self.latest, self.done, self.cancelled
            if cancelled:
                return
            if packet is not None and packet[0] != previous:
                previous = packet[0]
                yield packet
            elif done:
                return
