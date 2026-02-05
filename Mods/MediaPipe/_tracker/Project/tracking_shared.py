#!/usr/bin/python3

import mmap
import os
import struct
import time

MAGIC = b"SNTR"
VERSION = 1

HEADER_SIZE = 256
FRAME_SIZE = 3072
RING_SIZE = 256

MAX_BLENDSHAPES = 64
STATUS_MAX = 96
ERROR_MAX = 96

# Header layout (little-endian)
# 0   : magic (4s)
# 4   : version (u32)
# 8   : frame_size (u32)
# 12  : ring_size (u32)
# 16  : write_index (u32)
# 20  : sequence (u32)
# 24  : status_len (u32)
# 28  : error_len (u32)
# 32  : status bytes (STATUS_MAX)
# 32+STATUS_MAX : error bytes (ERROR_MAX)

HEADER_BASE_FMT = "<4sIIIIIII"
HEADER_BASE_SIZE = struct.calcsize(HEADER_BASE_FMT)
STATUS_OFFSET = 32
ERROR_OFFSET = STATUS_OFFSET + STATUS_MAX

# Frame layout (little-endian)
# 0    : timestamp_ms (u64)
# 8    : head_origin (3f)
# 20   : head_quat (4f)
# 36   : head_missing_time (f)
# 40   : hand_left_origin (3f)
# 52   : hand_left_rotation (9f)
# 88   : hand_left_score (f)
# 92   : hand_right_origin (3f)
# 104  : hand_right_rotation (9f)
# 140  : hand_right_score (f)
# 144  : hand_landmarks_left (21*3f)
# 396  : hand_landmarks_right (21*3f)
# 648  : blendshape_count (u32)
# 652  : blendshape_entries (MAX_BLENDSHAPES * 36 bytes)

FRAME_TIMESTAMP_OFFSET = 0
FRAME_HEAD_ORIGIN_OFFSET = 8
FRAME_HEAD_QUAT_OFFSET = 20
FRAME_HEAD_MISSING_OFFSET = 36
FRAME_HAND_LEFT_ORIGIN_OFFSET = 40
FRAME_HAND_LEFT_ROT_OFFSET = 52
FRAME_HAND_LEFT_SCORE_OFFSET = 88
FRAME_HAND_RIGHT_ORIGIN_OFFSET = 92
FRAME_HAND_RIGHT_ROT_OFFSET = 104
FRAME_HAND_RIGHT_SCORE_OFFSET = 140
FRAME_HAND_LANDMARKS_LEFT_OFFSET = 144
FRAME_HAND_LANDMARKS_RIGHT_OFFSET = 396
FRAME_BLEND_COUNT_OFFSET = 648
FRAME_BLEND_ENTRIES_OFFSET = 652

BLEND_ENTRY_SIZE = 36
BLEND_NAME_SIZE = 31  # plus 1 byte length


def _clamp(val, min_v, max_v):
    return max(min_v, min(max_v, val))


class SharedTrackingRingBufferWriter:
    def __init__(self, path):
        self.path = path
        self.fd = None
        self.map = None
        self.write_index = 0
        self.sequence = 0
        self._last_status = ""
        self._last_error = ""
        self._open()

    def _open(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o666)
        total_size = HEADER_SIZE + (FRAME_SIZE * RING_SIZE)
        os.ftruncate(self.fd, total_size)
        self.map = mmap.mmap(self.fd, total_size)
        self._write_header(status_str="", error_str="", reset=True)

    def close(self):
        if self.map:
            self.map.flush()
            self.map.close()
            self.map = None
        if self.fd:
            os.close(self.fd)
            self.fd = None

    def _write_header(self, status_str="", error_str="", reset=False):
        if reset:
            self.write_index = 0
            self.sequence = 0

        status_bytes = status_str.encode("utf-8")[:STATUS_MAX]
        error_bytes = error_str.encode("utf-8")[:ERROR_MAX]
        status_len = len(status_bytes)
        error_len = len(error_bytes)

        header = struct.pack(
            HEADER_BASE_FMT,
            MAGIC,
            VERSION,
            FRAME_SIZE,
            RING_SIZE,
            self.write_index,
            self.sequence,
            status_len,
            error_len)

        self.map.seek(0)
        self.map.write(header)

        # Status
        self.map.seek(STATUS_OFFSET)
        self.map.write(status_bytes)
        if status_len < STATUS_MAX:
            self.map.write(b"\x00" * (STATUS_MAX - status_len))

        # Error
        self.map.seek(ERROR_OFFSET)
        self.map.write(error_bytes)
        if error_len < ERROR_MAX:
            self.map.write(b"\x00" * (ERROR_MAX - error_len))

    def set_status(self, status_str):
        self._last_status = status_str
        self._last_error = ""
        self._write_header(status_str=self._last_status, error_str=self._last_error, reset=False)

    def set_error(self, error_str):
        self._last_error = error_str
        self._write_header(status_str=self._last_status, error_str=self._last_error, reset=False)

    def write_frame(self, data):
        if not self.map:
            return

        next_index = (self.write_index + 1) % RING_SIZE
        frame_offset = HEADER_SIZE + (next_index * FRAME_SIZE)
        view = memoryview(self.map)[frame_offset:frame_offset + FRAME_SIZE]
        view[:] = b"\x00" * FRAME_SIZE

        def pack_floats(offset, values):
            struct.pack_into("<" + ("f" * len(values)), view, offset, *values)

        # Timestamp
        timestamp_ms = int(time.time() * 1000)
        struct.pack_into("<Q", view, FRAME_TIMESTAMP_OFFSET, timestamp_ms)

        # Head
        head_origin = data.get("head_origin", [0.0, 0.0, 0.0])
        head_quat = data.get("head_quat", [0.0, 0.0, 0.0, 1.0])
        head_missing_time = float(data.get("head_missing_time", 9999.0))
        pack_floats(FRAME_HEAD_ORIGIN_OFFSET, head_origin)
        pack_floats(FRAME_HEAD_QUAT_OFFSET, head_quat)
        struct.pack_into("<f", view, FRAME_HEAD_MISSING_OFFSET, head_missing_time)

        # Hands
        hand_left_origin = data.get("hand_left_origin", [0.0, 0.0, 0.0])
        hand_left_rotation = data.get("hand_left_rotation", [[1.0, 0.0, 0.0],
                                                             [0.0, 1.0, 0.0],
                                                             [0.0, 0.0, 1.0]])
        hand_left_score = float(data.get("hand_left_score", 0.0))
        hand_right_origin = data.get("hand_right_origin", [0.0, 0.0, 0.0])
        hand_right_rotation = data.get("hand_right_rotation", [[1.0, 0.0, 0.0],
                                                               [0.0, 1.0, 0.0],
                                                               [0.0, 0.0, 1.0]])
        hand_right_score = float(data.get("hand_right_score", 0.0))

        pack_floats(FRAME_HAND_LEFT_ORIGIN_OFFSET, hand_left_origin)
        pack_floats(FRAME_HAND_LEFT_ROT_OFFSET, [
            hand_left_rotation[0][0], hand_left_rotation[0][1], hand_left_rotation[0][2],
            hand_left_rotation[1][0], hand_left_rotation[1][1], hand_left_rotation[1][2],
            hand_left_rotation[2][0], hand_left_rotation[2][1], hand_left_rotation[2][2]
        ])
        struct.pack_into("<f", view, FRAME_HAND_LEFT_SCORE_OFFSET, hand_left_score)

        pack_floats(FRAME_HAND_RIGHT_ORIGIN_OFFSET, hand_right_origin)
        pack_floats(FRAME_HAND_RIGHT_ROT_OFFSET, [
            hand_right_rotation[0][0], hand_right_rotation[0][1], hand_right_rotation[0][2],
            hand_right_rotation[1][0], hand_right_rotation[1][1], hand_right_rotation[1][2],
            hand_right_rotation[2][0], hand_right_rotation[2][1], hand_right_rotation[2][2]
        ])
        struct.pack_into("<f", view, FRAME_HAND_RIGHT_SCORE_OFFSET, hand_right_score)

        # Landmarks
        def flatten_landmarks(lms):
            flat = []
            for p in lms:
                flat.extend([float(p[0]), float(p[1]), float(p[2])])
            if len(flat) < 21 * 3:
                flat.extend([0.0] * ((21 * 3) - len(flat)))
            return flat[:21 * 3]

        lms_left = flatten_landmarks(data.get("hand_landmarks_left", []))
        lms_right = flatten_landmarks(data.get("hand_landmarks_right", []))
        pack_floats(FRAME_HAND_LANDMARKS_LEFT_OFFSET, lms_left)
        pack_floats(FRAME_HAND_LANDMARKS_RIGHT_OFFSET, lms_right)

        # Blendshapes
        blendshapes = data.get("blendshapes", {})
        if not isinstance(blendshapes, dict):
            blendshapes = {}
        blend_items = list(blendshapes.items())[:MAX_BLENDSHAPES]
        struct.pack_into("<I", view, FRAME_BLEND_COUNT_OFFSET, len(blend_items))

        blend_offset = FRAME_BLEND_ENTRIES_OFFSET
        for name, value in blend_items:
            name_bytes = str(name).encode("utf-8")[:BLEND_NAME_SIZE]
            name_len = len(name_bytes)
            struct.pack_into("<B", view, blend_offset, name_len)
            blend_offset += 1
            view[blend_offset:blend_offset + BLEND_NAME_SIZE] = \
                name_bytes + (b"\x00" * (BLEND_NAME_SIZE - name_len))
            blend_offset += BLEND_NAME_SIZE
            struct.pack_into("<f", view, blend_offset, float(value))
            blend_offset += 4

        # Update header last.
        self.write_index = next_index
        self.sequence = (self.sequence + 1) & 0xFFFFFFFF
        self._write_header(status_str=self._last_status, error_str=self._last_error, reset=False)
