"""Single consumer, one replaceable display packet. Driving never waits for a free slot."""
from threading import Condition, Thread


class LatestView:
    def __init__(self, render):
        self.render = render
        self.cv = Condition()
        self.pending = None
        self.closed = False
        self.error = None
        self.dropped = 0
        self.worker = Thread(target=self._consume, name='RV', daemon=True)
        self.worker.start()

    def submit(self, packet):
        if packet is None:
            raise ValueError('None is reserved for an empty slot')
        with self.cv:
            if self.closed or self.error:
                return False
            old = self.pending
            if old is not None:
                self.dropped += 1
            self.pending = packet
            self.cv.notify()
        # Drop the previous reference outside the lock.
        del old
        return True

    def _consume(self):
        try:
            while True:
                with self.cv:
                    self.cv.wait_for(lambda: self.closed or self.pending is not None)
                    if self.pending is None:
                        return
                    packet, self.pending = self.pending, None
                self.render(packet)
                del packet
        except Exception as exc:
            with self.cv:
                self.error = exc
                self.pending = None

    def close(self):
        with self.cv:
            self.closed = True
            self.cv.notify()
        self.worker.join()
        if self.error:
            raise RuntimeError('Display worker failed') from self.error

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

