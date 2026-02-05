#!/usr/bin/python3

import mediapipe
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2
import time
import threading
import numpy

import kiri_math

import os
import sys


import argparse
import re
import gc
import subprocess

import traceback
import tracking_shared

class MediaPipeTracker:

    def __init__(self):

        self.the_big_ugly_mutex = threading.Lock()

        self._tracker_worker_thread = None

        # We need these to avoid deadlocks. If we're queueing frames
        # faster than they can process, we'll hit a deadlock in
        # MediaPipe.
        self.frames_queued_face = 0
        self.frames_queued_hands = 0
        self.frames_queued_mutex = threading.Lock()
        self.should_quit_threads = False

        # Base capture polling interval (updated when interval settings change).
        self.minimum_frame_time = 0.008
        self.max_in_flight_face = 1
        self.max_in_flight_hands = 1
        self.in_flight_timeout_ms = 1000

        self.video_device_index = -1
        self.video_device_capture = None

        self.landmarker = None
        # self.landmarker_pose = None
        self.landmarker_hands = None

        last_hand_data_template = {
            "position" : numpy.array([0.0, 0.0, 0.0]),
            "rotation_matrix" : numpy.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            "rotation_quat" : [0.0, 0.0, 0.0, 1.0],
            "position_confidence" : 0.0,
            "position_confidence_time" : 0.0,
            "landmarks" : []
        }

        self.last_hand_data = {
            "left" : last_hand_data_template.copy(),
            "right" : last_hand_data_template.copy()
        }

        # FIXME: Arrange into dictionary.
        self.last_head_position = numpy.array([0.0, 0.0, 0.0])
        self.last_head_quat = numpy.array([0.0, 0.0, 0.0, 1.0])

        # FIXME: Seed with values?
        self.last_blendshapes = {}

        self.time_since_last_face_detection = 10.0

        # These are for more deadlock avoidance, so we can keep track
        # of how behind the hand tracker is.
        self._last_hand_result_timestamp = (time.time() * 1000)
        self._last_hand_detect_timestamp = (time.time() * 1000)
        self._last_face_result_timestamp = (time.time() * 1000)
        self._last_face_detect_timestamp = (time.time() * 1000)

        # Higher = takes longer to establish confidence, but takes
        # longer to start tracking. A bit better at filtering out
        # the bad stuff, though.
        # FIXME: Make settable.
        self.confidence_time_threshold = 0.0

        # Time to wait before registering hands after we detected that
        # the number of hands has changed.
        self.time_since_hand_count_changed_threshold = 0.0

        self.hand_position_scale = numpy.array([7.0, 7.0, 3.5])
        self.hand_position_offset = numpy.array([0.0, -0.14, 0.0])
        self.hand_to_head_scale = 2.0

        # Performance settings.
        self.use_gpu_delegate = True
        self.hand_input_scale = 1.0
        self.min_face_interval_ms = 33
        self.min_hand_interval_ms = 8
        self.enable_hand_tracking = True
        self.capture_fps_target = 60.0

        # Hand detector confidence thresholds.
        self.hand_detection_confidence = 0.40
        self.hand_tracking_confidence = 0.50
        self.hand_presence_confidence = 0.35

        # Shared memory buffer (writer).
        self.shared_buffer = None
        self.shared_buffer_path = ""
        self._reinit_requested = False
        self.runtime_backend_face = "Unknown"
        self.runtime_backend_hands = "Unknown"
        self._reset_perf_counters()
        self._recompute_minimum_frame_time()

    def _reset_perf_counters(self):
        now = time.time()
        self._perf_window_start_time = now
        self._perf_captured_frames = 0
        self._perf_output_frames = 0
        self._perf_face_callbacks = 0
        self._perf_hand_callbacks = 0

    def _maybe_log_perf_stats(self):
        elapsed = time.time() - self._perf_window_start_time
        if elapsed < 2.0:
            return

        with self.frames_queued_mutex:
            queued_hands = self.frames_queued_hands
            queued_face = self.frames_queued_face

        capture_fps = float(self._perf_captured_frames) / elapsed
        output_fps = float(self._perf_output_frames) / elapsed
        face_callback_fps = float(self._perf_face_callbacks) / elapsed
        hand_callback_fps = float(self._perf_hand_callbacks) / elapsed

        self._write_log(
            "Perf: capture=%.1f output=%.1f face_cb=%.1f hand_cb=%.1f qh=%d qf=%d backend(face=%s,hands=%s)" % (
                capture_fps,
                output_fps,
                face_callback_fps,
                hand_callback_fps,
                queued_hands,
                queued_face,
                self.runtime_backend_face,
                self.runtime_backend_hands))
        self._reset_perf_counters()

    def _recompute_minimum_frame_time(self):
        frame_intervals = []
        if self.min_face_interval_ms > 0:
            frame_intervals.append(float(self.min_face_interval_ms) / 1000.0)
        if self.min_hand_interval_ms > 0:
            frame_intervals.append(float(self.min_hand_interval_ms) / 1000.0)

        if len(frame_intervals) == 0:
            # No rate limiting requested. Keep a small sleep to avoid a busy loop.
            self.minimum_frame_time = 0.004
            return

        self.minimum_frame_time = max(0.004, min(frame_intervals))

    def _close_video_device(self):

        with self.the_big_ugly_mutex:
            self.video_device_capture = None

    def _open_video_device(self):

        with self.the_big_ugly_mutex:

            if self.video_device_index == -1:
                self.video_device_capture = None
                return

            # Check to make sure we don't already have the device open.
            if self.video_device_capture != None:
                return

            # Try opening it!
            self._write_log("Opening a video device!")

            backend = None
            if sys.platform == "darwin":
                backend = getattr(cv2, "CAP_AVFOUNDATION", None)
            if backend is not None:
                self.video_device_capture = cv2.VideoCapture(int(self.video_device_index), backend)
            else:
                self.video_device_capture = cv2.VideoCapture(int(self.video_device_index))

            # Enforce low-res capture for performance reasons.
            try:
                self.video_device_capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.video_device_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                self.video_device_capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self.video_device_capture.set(cv2.CAP_PROP_FPS, self.capture_fps_target)
            except Exception as e:
                # Failed? Whatever. Just use the resolution it's stuck with.
                pass

            if self.video_device_capture.isOpened():
                actual_width = int(self.video_device_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
                actual_height = int(self.video_device_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
                actual_fps = float(self.video_device_capture.get(cv2.CAP_PROP_FPS))
                self._write_log(
                    "Video device acquired (%dx%d @ %.1f fps, target %.1f)" % (
                        actual_width,
                        actual_height,
                        actual_fps,
                        float(self.capture_fps_target)))
            else:
                self.video_device_capture = None
                error_string = "Failed to open video device: %s" % str(self.video_device_index)
                self._write_log(error_string)
                if self.shared_buffer:
                    self.shared_buffer.set_error(error_string)

    def _init_mediapipe(self):

        BaseOptions = mediapipe.tasks.BaseOptions
        FaceLandmarker = mediapipe.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mediapipe.tasks.vision.FaceLandmarkerOptions
        FaceLandmarkerResult = mediapipe.tasks.vision.FaceLandmarkerResult
        HandLandmarkerOptions = mediapipe.tasks.vision.HandLandmarkerOptions
        HandLandmarkerResult = mediapipe.tasks.vision.HandLandmarkerResult
        VisionRunningMode = mediapipe.tasks.vision.RunningMode

        asset_path = os.path.abspath(os.path.dirname(__file__))

        face_landmarker_path = os.path.join(asset_path, "face_landmarker.task")
        # FIXME: Last minute breakages.
        # pose_landmarker_path = os.path.join(asset_path, "pose_landmarker.task")
        hand_landmarker_path = os.path.join(asset_path, "hand_landmarker.task")

        gpu_delegate_warning_logged = False
        def make_base_options(model_path):
            nonlocal gpu_delegate_warning_logged
            if self.use_gpu_delegate:
                try:
                    return (
                        BaseOptions(
                            model_asset_path = model_path,
                            delegate = BaseOptions.Delegate.GPU),
                        "GPU")
                except Exception as e:
                    if not gpu_delegate_warning_logged:
                        self._write_log("GPU delegate unavailable, falling back to CPU: " + str(e))
                        gpu_delegate_warning_logged = True
            return (BaseOptions(model_asset_path = model_path), "CPU")

        face_base_options, face_backend = make_base_options(face_landmarker_path)
        hands_base_options, hands_backend = make_base_options(hand_landmarker_path)

        options = mediapipe.tasks.vision.FaceLandmarkerOptions(
            base_options = face_base_options,
            running_mode = VisionRunningMode.LIVE_STREAM,
            output_face_blendshapes = True,
            output_facial_transformation_matrixes = True,
            result_callback = self._handle_result_face)

        # FIXME: Last minute breakages.
        # options_pose = mediapipe.tasks.vision.PoseLandmarkerOptions(
        #     base_options = BaseOptions(model_asset_path = pose_landmarker_path),
        #     running_mode = VisionRunningMode.LIVE_STREAM,
        #     output_segmentation_masks = False,
        #     result_callback = self._handle_result_pose)

        options_hands = mediapipe.tasks.vision.HandLandmarkerOptions(
            base_options = hands_base_options,
            running_mode = VisionRunningMode.LIVE_STREAM,
            num_hands = 2,

            min_hand_detection_confidence = self.hand_detection_confidence,
            min_tracking_confidence = self.hand_tracking_confidence,
            min_hand_presence_confidence = self.hand_presence_confidence,

            result_callback = self._handle_result_hands)

        self._shutdown_mediapipe()

        self._write_log("Init face landmarker...")
        self.landmarker = FaceLandmarker.create_from_options(options)

        # self._write_log("Init pose landmarker...")
        # self.landmarker_pose = vision.PoseLandmarker.create_from_options(options_pose)

        self._write_log("Init hand landmarker...")
        self.landmarker_hands = vision.HandLandmarker.create_from_options(options_hands)

        self.runtime_backend_face = face_backend
        self.runtime_backend_hands = hands_backend
        self._write_log(
            "Runtime backend: face=%s hands=%s" % (
                self.runtime_backend_face,
                self.runtime_backend_hands))

        self._write_log("Init done")

    def _write_log(self, *args):
        try:
            print(*args)
        except Exception as e:
            # Concerning...
            pass
        try:
            if self.shared_buffer:
                self.shared_buffer.set_status(" ".join(str(s) for s in args))
        except Exception as e:
            pass

    # Create a face landmarker instance with the live stream mode:
    def _handle_result_face(
            self,
            result: mediapipe.tasks.vision.FaceLandmarkerResult,
            output_image: mediapipe.Image, timestamp_ms: int):

        self._last_face_result_timestamp = timestamp_ms
        self._perf_face_callbacks += 1

        for transform in result.facial_transformation_matrixes:
            self.time_since_last_face_detection = 0.0
            self.last_head_position = kiri_math.get_origin_from_mediapipe_transform_matrix(transform) / 100.0
            self.last_head_quat = kiri_math.quaternion_mirror_rotation_on_x_axis(
                kiri_math.matrix_to_quaternion(transform))

        for face in result.face_blendshapes:
            self.time_since_last_face_detection = 0.0
            for shape in face:

                # FIXME: Make this scaling value configurable. And
                # move it into Godot.
                self.last_blendshapes[shape.category_name] = shape.score # normalized

        with self.frames_queued_mutex:
            self.frames_queued_face = max(0, self.frames_queued_face - 1)

    # FIXME: If we ever come back to it, finish this.
    def _handle_result_pose(
            self,
            x, output_image: mediapipe.Image, timestamp_ms: int):
        for y in x.pose_world_landmarks:
            pass

    def _handle_result_hands(
            self,
            result: mediapipe.tasks.vision.HandLandmarkerResult,
            output_image: mediapipe.Image, timestamp_ms: int):

        self._last_hand_result_timestamp = timestamp_ms
        self._perf_hand_callbacks += 1
        # self._write_log("HAND RESULTS: ", timestamp_ms)
        # return

        with self.frames_queued_mutex:
            self.frames_queued_hands = max(0, self.frames_queued_hands - 1)

        # Check if hand count changed. Pause tracking for a moment if we
        # did.
        if self.last_hand_count != len(result.hand_landmarks):
            self.last_hand_count = len(result.hand_landmarks)
            self.time_since_hand_count_changed = 0.0
        else:
            self.time_since_hand_count_changed += 1.0
        if self.time_since_hand_count_changed < self.time_since_hand_count_changed_threshold:
            return

        # Default confidence to zero in case we don't see any hand
        # tracking data for a hand.
        self.last_hand_data["right"]["position_confidence"] = 0.0
        self.last_hand_data["left"]["position_confidence"] = 0.0

        assert(
            len(result.hand_landmarks) == len(result.hand_world_landmarks) and
            len(result.hand_landmarks) == len(result.hand_landmarks))

        hands_seen = {
            "left" : False,
            "right" : False
        }

        for index in range(0, len(result.hand_landmarks)):

            hand_landmarks = result.hand_landmarks[index]
            hand_world_landmarks = result.hand_world_landmarks[index]
            handedness = result.handedness[index]

            vec_middle_of_knuckles = (
                kiri_math.landmark_to_vector(result.hand_world_landmarks[index][5]) + \
                kiri_math.landmark_to_vector(result.hand_world_landmarks[index][17])) / 2.0

            # This is really the hand "forward".
            vec_wrist_to_knuckles = \
                vec_middle_of_knuckles - \
                kiri_math.landmark_to_vector(result.hand_world_landmarks[index][0])
            vec_wrist_to_knuckles = \
                vec_wrist_to_knuckles / numpy.linalg.norm(vec_wrist_to_knuckles)

            # Direction of the knuckles (outer side towards thumb side)
            vec_knuckles_direction = \
                kiri_math.landmark_to_vector(result.hand_world_landmarks[index][5]) - \
                kiri_math.landmark_to_vector(result.hand_world_landmarks[index][17])
            vec_knuckles_direction = \
                vec_knuckles_direction / numpy.linalg.norm(vec_knuckles_direction)

            vec_up = numpy.cross(
                vec_wrist_to_knuckles,
                vec_knuckles_direction)

            vec_towards_thumb = numpy.cross(
                vec_wrist_to_knuckles,
                vec_up)

            # vec_wrist_to_knuckles = +x or -x, depending on hand
            # vec_up = +y
            # vec_towards_thumb = +z


            # ----------------------------------------------------------------------

            # TODO: Lerp hands back to rest position when not visible.
            #   Why? Because the last tracked position of a hand we
            #   haven't seen in a while is confusing our fallback
            #   left/right hand detection.

            # Get viewspace origin.
            hand_viewspace_origin = kiri_math.get_hand_viewspace_origin(
                hand_landmarks,
                hand_world_landmarks,
                #9/5) # FIXME: Hardcoded value. Add calibration.
                self.hand_to_head_scale,
                self.hand_position_scale,
                self.hand_position_offset)

            # Decide handedness.
            handedness_decided = ""
            used_handedness_fallback = False
            handedness_score = 0.0
            min_confidence_threshold = 0.55
            raw_handedness_side = ""
            if len(handedness) > 0:
                if len(handedness) > 1:
                    assert(handedness[0].score > handedness[1].score)

                handedness_score = float(handedness[0].score)

                if handedness[0].category_name == "Right":
                    raw_handedness_side = "right"
                elif handedness[0].category_name == "Left":
                    raw_handedness_side = "left"

                # Trust handedness when confidence is high, but keep side
                # assignment sticky once a side has been tracked well.
                if len(raw_handedness_side) > 0:
                    sticky_confidence = float(
                        self.last_hand_data[raw_handedness_side]["position_confidence"])
                    if handedness_score >= min_confidence_threshold or sticky_confidence >= 0.60:
                        handedness_decided = raw_handedness_side

            if len(handedness_decided) == 0:
                used_handedness_fallback = True
                # Low confidence during fast motion is common. Fallback to
                # whichever tracked hand was closest to this frame's position.
                var_left_dist = numpy.linalg.norm(
                    self.last_hand_data["left"]["position"] - hand_viewspace_origin)
                var_right_dist = numpy.linalg.norm(
                    self.last_hand_data["right"]["position"] - hand_viewspace_origin)
                if var_left_dist <= var_right_dist:
                    handedness_decided = "left"
                else:
                    handedness_decided = "right"

                # Avoid assigning both detections to the same side in one frame.
                if hands_seen[handedness_decided]:
                    if handedness_decided == "left":
                        handedness_decided = "right"
                    else:
                        handedness_decided = "left"

            if handedness_decided in hands_seen:
                hands_seen[handedness_decided] = True

                # Low-confidence fast-motion frames still contribute enough
                # confidence to keep tracking responsive.
                confidence_increment = max(handedness_score, 0.25)
                if used_handedness_fallback:
                    confidence_increment = max(confidence_increment, 0.35)
                if handedness_score < min_confidence_threshold:
                    confidence_increment *= 0.6
                self.last_hand_data[handedness_decided][
                    "position_confidence_time"] += confidence_increment

            # Flip some axes for different hands, because the thumb is
            # facing the opposite direction on the left hand, but we
            # still need the same coordinate space as the right hand.
            #
            # We're really just using vec_towards_thumb as a kind of
            # horizontal axis for the rotation matrixm, anyway.
            vec_horizontal = vec_towards_thumb
            if len(handedness) > 0 and handedness_decided == "left":
                vec_horizontal *= -1

            # General coordinate space wiggling.
            vec_up *= -1

            # Generate a hand rotation matrix.
            mat_hand_rotation = numpy.array([
                vec_wrist_to_knuckles  / numpy.linalg.norm(vec_wrist_to_knuckles),
                vec_up                 / numpy.linalg.norm(vec_up),
                vec_horizontal         / numpy.linalg.norm(vec_horizontal)
                ])

            # Convert all landmarks to hand-local space and add them to
            # the output list.
            wrist_position_local = \
                kiri_math.landmark_to_vector(result.hand_world_landmarks[index][0])
            output_hand_landmarks = []
            for i in range(0, len(result.hand_world_landmarks[index])):
                local_pos = (kiri_math.landmark_to_vector(result.hand_world_landmarks[index][i]) -
                         wrist_position_local)
                output_hand_landmarks.append(
                    mat_hand_rotation.dot(local_pos))

            # Set outputs.
            if len(handedness_decided):

                hand_to_change = self.last_hand_data[handedness_decided]
                if hand_to_change["position_confidence_time"] >= self.confidence_time_threshold:
                    hand_to_change["position"] = hand_viewspace_origin

                    # Handedness confidence often tanks when the hand moves away
                    # from face center. Keep a floor for fallback-assigned hands
                    # so Godot does not drop otherwise valid tracking updates.
                    output_tracking_score = handedness_score
                    if used_handedness_fallback:
                        output_tracking_score = max(output_tracking_score, 0.35)
                    else:
                        output_tracking_score = max(output_tracking_score, 0.35)

                    hand_to_change["position_confidence"] = output_tracking_score
                    hand_to_change["rotation_matrix"] = mat_hand_rotation
                    hand_to_change["landmarks"] = output_hand_landmarks

        # Reset any hand that we haven't seen this frame.
        for hand in hands_seen.keys():
            if not hands_seen[hand]:
                self.last_hand_data[hand]["position_confidence_time"] = 0.0

    def _tracker_worker_thread_func(self):

        try:


            # Deadlock-avoidance.

            self._write_log("locking mutex before init mediapipe")
            with self.the_big_ugly_mutex:

                if not self.shared_buffer:
                    try:
                        tmp_path = os.path.join("/tmp", "snekstudio_tracking_shm.bin")
                        self.shared_buffer = tracking_shared.SharedTrackingRingBufferWriter(tmp_path)
                        self.shared_buffer_path = tmp_path
                    except Exception as e:
                        self._write_log("Failed to open default shared buffer: " + str(e))

                self._init_mediapipe()
                self._reinit_requested = False

                self._write_log("Initializing MediaPipe")

                # Re-init hand tracking data every time we restart the
                # tracker.
                for side in ["left", "right"]:
                    self.last_hand_data[side]["position"]             = numpy.array([0.0, 0.0, 0.0])
                    self.last_hand_data[side]["position_confidence"]  = 0.0
                    self.last_hand_data[side]["rotation_matrix"]      = numpy.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
                    self.last_hand_data[side]["landmarks"]            = []

                # We'll pause tracking if another hand has come on-screen, because it
                # can get confused between the two of them when one has the wrong
                # handedness (but we can't easily distinguish it yet from the one that's
                # already on-screen). FIXME: Do it with a distance-check?
                self.time_since_hand_count_changed = 0.0

                self.last_hand_count = 0

                self.debug_try_closest_hand_when_confidence_low = False
                self._reset_perf_counters()

            input_image = None
            success = True
            start_time = time.time()
            frame_count = 0

            # We'll send this when we're panicking from too many frames queued, as
            # a last-ditch attempt to un-clog the queue before we get a deadlock
            # thanks to the MediaPipe bug.
            if sys.platform == "darwin":
                blank_image_cv2 = numpy.zeros((1,1,4), dtype=numpy.uint8)
                blank_image_mp = mediapipe.Image(
                    mediapipe.ImageFormat.SRGBA,
                    data=blank_image_cv2)
            else:
                blank_image_cv2 = numpy.zeros((1,1,3), dtype=numpy.uint8)
                blank_image_mp = mediapipe.Image(
                    mediapipe.ImageFormat.SRGB,
                    data=blank_image_cv2)

            # Main capturing loop.
            last_frame_time = 0
            while not self.should_quit_threads:

                # Wait for the minimum frame time.
                time_to_sleep = self.minimum_frame_time - (time.time() - last_frame_time)
                if time_to_sleep > 0.0:
                    time.sleep(time_to_sleep)

                # If the video device got disconnected, reconnect it.
                try:
                    self._open_video_device()
                except Exception as e:
                    # We're going to ignore failures to open the
                    # device on this thread, so the thread keeps
                    # going, and the hosting application can still
                    # switch it on the main thread.
                    pass

                with self.the_big_ugly_mutex:

                    if self._reinit_requested:
                        self._write_log("Reinitializing MediaPipe...")
                        self._init_mediapipe()
                        self._reinit_requested = False

                    last_frame_time = time.time()
                    last_timestamp_used = int(time.time() * 1000)

                    # Capture a frame.
                    if self.video_device_capture:
                        success, image = self.video_device_capture.read()
                    else:
                        # No camera connected at the moment. Just feed in
                        # blank images.
                        success = True
                        image = blank_image_cv2.copy()

                    if success:
                        self._perf_captured_frames += 1

                        # Convert image to MediaPipe.
                        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                        hand_image = image
                        if self.hand_input_scale != 1.0:
                            try:
                                scale = float(self.hand_input_scale)
                                if scale < 0.25:
                                    scale = 0.25
                                if scale > 1.0:
                                    scale = 1.0
                                if scale != 1.0:
                                    new_w = max(2, int(image.shape[1] * scale))
                                    new_h = max(2, int(image.shape[0] * scale))
                                    hand_image = cv2.resize(
                                        image, (new_w, new_h),
                                        interpolation=cv2.INTER_AREA)
                            except Exception as e:
                                hand_image = image
                        # FIXME: Find out why we do this. I think it was
                        # mentioned in the MediaPipe tutorial.
                        image.flags.writeable = False
                        hand_image.flags.writeable = False

                        # On macOS, MediaPipe's internal Metal GPU pipeline
                        # crashes with SRGB (3-channel) images because the
                        # CVPixelBuffer conversion only supports SRGBA
                        # (4-channel). Convert to RGBA to avoid the crash.
                        if sys.platform == "darwin":
                            image_for_mp = cv2.cvtColor(image, cv2.COLOR_RGB2RGBA)
                            hand_image_for_mp = cv2.cvtColor(hand_image, cv2.COLOR_RGB2RGBA)
                            mp_image_face = mediapipe.Image(
                                image_format=mediapipe.ImageFormat.SRGBA,
                                data=image_for_mp)
                            mp_image_hands = mediapipe.Image(
                                image_format=mediapipe.ImageFormat.SRGBA,
                                data=hand_image_for_mp)
                        else:
                            mp_image_face = mediapipe.Image(
                                image_format=mediapipe.ImageFormat.SRGB,
                                data=image)
                            mp_image_hands = mediapipe.Image(
                                image_format=mediapipe.ImageFormat.SRGB,
                                data=hand_image)

                        # Generate a timestamp to feed into the MediaPipe
                        # system. If we're still somehow inside the same
                        # millisecond as the last processed image, then skip
                        # this frame.
                        this_time = int(time.time() * 1000)
                        if this_time <= last_timestamp_used:
                            continue

                        # This will get reset immediately if we detect
                        # a face. Otherwise it'll be how many frames
                        # since the last face detection.
                        self.time_since_last_face_detection += 1.0

                        # Face: keep at most one in-flight frame and enforce interval.
                        face_in_flight = False
                        with self.frames_queued_mutex:
                            face_in_flight = self.frames_queued_face >= self.max_in_flight_face

                        var_face_interval_ok = (this_time - self._last_face_detect_timestamp) >= self.min_face_interval_ms

                        if not var_face_interval_ok:
                            face_in_flight = True

                        if face_in_flight:
                            if this_time - self._last_face_detect_timestamp > self.in_flight_timeout_ms:
                                self._write_log("Face landmarker timeout, restarting.")
                                try:
                                    self.landmarker._runner.restart()
                                except Exception as e:
                                    pass
                                with self.frames_queued_mutex:
                                    self.frames_queued_face = 0
                        elif var_face_interval_ok:
                            with self.frames_queued_mutex:
                                self.frames_queued_face += 1
                            self._last_face_detect_timestamp = this_time
                            self.landmarker.detect_async(mp_image_face, this_time)

                        # Hands

                        # Hands: keep at most one in-flight frame and enforce interval.
                        hands_in_flight = False
                        with self.frames_queued_mutex:
                            hands_in_flight = self.frames_queued_hands >= self.max_in_flight_hands

                        var_hand_interval_ok = (this_time - self._last_hand_detect_timestamp) >= self.min_hand_interval_ms

                        if not var_hand_interval_ok:
                            hands_in_flight = True

                        if hands_in_flight:
                            if this_time - self._last_hand_detect_timestamp > self.in_flight_timeout_ms:
                                self._write_log("Hand landmarker timeout, restarting.")
                                try:
                                    self.landmarker_hands._runner.restart()
                                except Exception as e:
                                    pass
                                with self.frames_queued_mutex:
                                    self.frames_queued_hands = 0
                        elif var_hand_interval_ok and self.enable_hand_tracking:
                            with self.frames_queued_mutex:
                                self.frames_queued_hands += 1
                            self.landmarker_hands.detect_async(mp_image_hands, this_time)
                            self._last_hand_detect_timestamp = this_time

                        # Track the last timestamp because we have to keep
                        # these monotonically increasing and we can't send
                        # the same timestamp twice.
                        last_timestamp_used = this_time

                        # Generate the dictionary we're going to send back
                        # to SnekStudio.
                        if not self.enable_hand_tracking:
                            self.last_hand_data["left"]["position_confidence"] = 0.0
                            self.last_hand_data["right"]["position_confidence"] = 0.0
                            self.last_hand_data["left"]["landmarks"] = []
                            self.last_hand_data["right"]["landmarks"] = []

                        output_data = {
                            "hand_left_origin" :
                                self.last_hand_data["left"]["position"].tolist(),
                            "hand_left_rotation" :
                                self.last_hand_data["left"]["rotation_matrix"].tolist(),
                            "hand_left_score" :
                                self.last_hand_data["left"]["position_confidence"],
                            "hand_right_origin" :
                                self.last_hand_data["right"]["position"].tolist(),
                            "hand_right_rotation" :
                                self.last_hand_data["right"]["rotation_matrix"].tolist(),
                            "hand_right_score" :
                                self.last_hand_data["right"]["position_confidence"],
                            "head_origin" :
                                self.last_head_position.tolist(),
                            "head_quat" :
                                self.last_head_quat.tolist(),
                            "blendshapes" : self.last_blendshapes,
                            "head_missing_time" : self.time_since_last_face_detection
                        }

                        output_landmarks_left = []
                        for k in self.last_hand_data["left"]["landmarks"]:
                            output_landmarks_left.append(k.tolist())

                        output_landmarks_right = []
                        for k in self.last_hand_data["right"]["landmarks"]:
                            output_landmarks_right.append(k.tolist())

                        output_data["hand_landmarks_left"] = output_landmarks_left
                        output_data["hand_landmarks_right"] = output_landmarks_right

                        with self.frames_queued_mutex:
                            status_packet_str = "Tracking data sending. (Queue: %2d hand, %2d face)" % (self.frames_queued_hands, self.frames_queued_face)

                        # FIXME: This is too spammy.
                        # self._write_log(status_packet_str)

                        # Output the frame to shared buffer.
                        if self.shared_buffer:
                            self.shared_buffer.write_frame(output_data)
                            self._perf_output_frames += 1

                        self._maybe_log_perf_stats()

            self._write_log("Quitting")

        except Exception as e:

            exception_string_generator = traceback.TracebackException.from_exception(e)
            exception_string = "".join(exception_string_generator.format())
            self._write_log(exception_string)
            if self.shared_buffer:
                try:
                    self.shared_buffer.set_error(exception_string)
                except Exception as e2:
                    pass

    def start_tracker(self):

        if self._tracker_worker_thread:
            stop_tracker()

        assert(not self._tracker_worker_thread)
        self._write_log("Starting worker thread.")
        self._tracker_worker_thread = threading.Thread(
            target=self._tracker_worker_thread_func,
            daemon=True)
        self._tracker_worker_thread.start()
        self._write_log("Starting worker thread done.")

    def stop_tracker(self):

        assert(self._tracker_worker_thread)
        self.should_quit_threads = True
        self._write_log("Waiting for worker thread to join.")
        self._tracker_worker_thread.join()
        self._write_log("Worker thread joined.")
        self._tracker_worker_thread = None
        self.should_quit_threads = False


    # Set to -1 to just release all devices.
    #
    # FIXME: Merge into update_settings.
    def set_video_device_number(self, new_number):

        if sys.platform == "darwin":
            try:
                if int(new_number) >= 1000:
                    new_number = int(new_number) % 100
            except Exception:
                pass

        if self.video_device_index != new_number:
            with self.the_big_ugly_mutex:
                self.video_device_index = new_number
            self._close_video_device()
            self._open_video_device()

    # Set shared memory path (ring buffer file).
    def set_shared_memory_path(self, new_path):
        with self.the_big_ugly_mutex:
            self.shared_buffer_path = new_path
            try:
                if self.shared_buffer:
                    self.shared_buffer.close()
                self.shared_buffer = tracking_shared.SharedTrackingRingBufferWriter(new_path)
            except Exception as e:
                self.shared_buffer = None
                self._write_log("Failed to open shared buffer: " + str(e))

    # FIXME: Merge into update_settings.
    def set_hand_confidence_time_threshold(self, new_number):
        with self.the_big_ugly_mutex:
            try:
                self.confidence_time_threshold = max(0.0, float(new_number))
            except Exception:
                pass

    # FIXME: Merge into update_settings.
    def set_hand_count_change_time_threshold(self, new_number):
        with self.the_big_ugly_mutex:
            try:
                self.time_since_hand_count_changed_threshold = max(0.0, float(new_number))
            except Exception:
                pass

    def update_settings(self, new_settings_dict):

        if "hand_position_scale" in new_settings_dict:
            self.hand_position_scale = new_settings_dict["hand_position_scale"]
        if "hand_position_offset" in new_settings_dict:
            self.hand_position_offset = new_settings_dict["hand_position_offset"]
        if "hand_to_head_scale" in new_settings_dict:
            self.hand_to_head_scale = new_settings_dict["hand_to_head_scale"]
        if "use_gpu_delegate" in new_settings_dict:
            new_use_gpu_delegate = bool(new_settings_dict["use_gpu_delegate"])
            if new_use_gpu_delegate != self.use_gpu_delegate:
                self.use_gpu_delegate = new_use_gpu_delegate
                self._reinit_requested = True
        if "hand_input_scale" in new_settings_dict:
            try:
                scale = float(new_settings_dict["hand_input_scale"])
                if scale < 0.25:
                    scale = 0.25
                if scale > 1.0:
                    scale = 1.0
                self.hand_input_scale = scale
            except Exception as e:
                pass
        if "min_face_interval_ms" in new_settings_dict:
            try:
                self.min_face_interval_ms = max(0, int(new_settings_dict["min_face_interval_ms"]))
            except Exception as e:
                pass
        if "min_hand_interval_ms" in new_settings_dict:
            try:
                self.min_hand_interval_ms = max(0, int(new_settings_dict["min_hand_interval_ms"]))
            except Exception as e:
                pass
        self._recompute_minimum_frame_time()
        if "enable_hand_tracking" in new_settings_dict:
            self.enable_hand_tracking = bool(new_settings_dict["enable_hand_tracking"])

    def _shutdown_mediapipe(self):

        if self.landmarker:
            self.landmarker.close()
        # if self.landmarker_pose:
        #     self.landmarker_pose.close()
        if self.landmarker_hands:
            self.landmarker_hands.close()

        self.landmarker = None
        # self.landmarker_pose = None
        self.landmarker_hands = None

        # Grumblegrumblegrumble...
        gc.collect()

    def __del__(self):
        with self.the_big_ugly_mutex:
            self._close_video_device()
            self._shutdown_mediapipe()




# ----------------------------------------------------------------------
mediapipe_controller =  MediaPipeTracker()
native_helper_process = None


# ----------------------------------------------------------------------
# External interface (called from Godot)

def start_tracker():
    global mediapipe_controller
    mediapipe_controller.start_tracker()

def stop_tracker():
    global mediapipe_controller
    mediapipe_controller.stop_tracker()

# Set to -1 to just release all devices.
#
# FIXME: Merge into update_settings.
def set_video_device_number(new_number):
    global mediapipe_controller
    mediapipe_controller.set_video_device_number(new_number)

# FIXME: Merge into update_settings.
def set_shared_memory_path(new_path):
    global mediapipe_controller
    mediapipe_controller.set_shared_memory_path(new_path)

# FIXME: Merge into update_settings.
def set_hand_confidence_time_threshold(new_number):
    global mediapipe_controller
    mediapipe_controller.set_hand_confidence_time_threshold(new_number)

# FIXME: Merge into update_settings.
def set_hand_count_change_time_threshold(new_number):
    global mediapipe_controller
    mediapipe_controller.set_hand_count_change_time_threshold(new_number)

def update_settings(new_settings_dict):
    global mediapipe_controller
    mediapipe_controller.update_settings(new_settings_dict)

def start_native_helper_process(binary_path, arg_list):
    global native_helper_process
    global mediapipe_controller

    stop_native_helper_process()

    try:
        command = [str(binary_path)]
        if isinstance(arg_list, list):
            command += [str(v) for v in arg_list]
        native_helper_process = subprocess.Popen(command)
        mediapipe_controller._write_log(
            "Started native helper process. PID=%d" % native_helper_process.pid)
        return int(native_helper_process.pid)
    except Exception as e:
        mediapipe_controller._write_log(
            "Failed to start native helper process: " + str(e))
        native_helper_process = None
        return -1

def stop_native_helper_process():
    global native_helper_process
    global mediapipe_controller

    if native_helper_process is None:
        return

    try:
        native_helper_process.terminate()
        native_helper_process.wait(timeout=1.0)
    except Exception:
        try:
            native_helper_process.kill()
        except Exception:
            pass

    mediapipe_controller._write_log("Stopped native helper process.")
    native_helper_process = None


def enumerate_camera_devices():

    from cv2_enumerate_cameras import enumerate_cameras

    capture_api_preference=cv2.CAP_ANY

    # Having issues with GSTREAMER sources, so let's just use V4L only.
    if sys.platform == "linux":
        capture_api_preference = cv2.CAP_V4L2
    elif sys.platform == "darwin":
        capture_api_preference = getattr(cv2, "CAP_AVFOUNDATION", cv2.CAP_ANY)

    # On Linux, we sometimes see stuff showing up as just "video#", so
    # let's at least try to correlate paths and IDs from
    # /dev/v4l/by-id .
    path_to_name_mappings = {}
    if sys.platform == "linux":
        try:
            device_id_list = os.listdir("/dev/v4l/by-id")
            for device_id in device_id_list:
                full_link_path = os.path.join("/dev/v4l/by-id", device_id)
                actual_dev_file = os.path.abspath(os.path.join("/dev/v4l/by-id", os.readlink(full_link_path)))
                path_to_name_mappings[actual_dev_file] = device_id
        except IOError:
            pass

    all_camera_data = []

    for camera_info in enumerate_cameras(apiPreference=capture_api_preference):

        camera_name = camera_info.name

        if re.match("video[0-9]+", camera_info.name):
            if camera_info.path in path_to_name_mappings:
                camera_name = path_to_name_mappings[camera_info.path]

        # Figure out the backend.
        backend_index = camera_info.backend
        if sys.platform == "linux":
            # For some reason, in Linux the backend is stored in the
            # index and not the backend field.
            backend_index = camera_info.index - (camera_info.index % 100)
        backend_name = cv2.videoio_registry.getBackendName(backend_index)

        camera_data = {
            "name" : camera_name,
            "backend" : backend_name,
            "path" : camera_info.path,
            "index" : camera_info.index
        }

        all_camera_data.append(camera_data)

    return all_camera_data
