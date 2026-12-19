"""The uploaded images, kept in memory only.

An upload is never written to disk. The server remembers the last few uploaded
images so that /api/heatmap can be called after /api/predict without sending
the file again. When the cache is full, the image that was used longest ago is
forgotten.
"""
import secrets
import threading
from collections import OrderedDict


class ImageCache:
    def __init__(self, size=16):
        self.size = size
        self.images = OrderedDict()            # image_id -> PIL image, oldest first
        self.lock = threading.Lock()           # requests run in several threads

    def put(self, img):
        """Remember an image. Returns its new id."""
        image_id = "u-" + secrets.token_hex(8)
        with self.lock:
            self.images[image_id] = img
            while len(self.images) > self.size:
                self.images.popitem(last=False)          # forget the oldest
        return image_id

    def get(self, image_id):
        """The image with this id, or None if it is unknown or forgotten."""
        with self.lock:
            if image_id not in self.images:
                return None
            self.images.move_to_end(image_id)            # used now, so it is the newest again
            return self.images[image_id]
