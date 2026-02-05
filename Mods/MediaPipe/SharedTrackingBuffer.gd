extends RefCounted
class_name SharedTrackingBuffer

const MAGIC = "SNTR"
const HEADER_SIZE = 256
const FRAME_SIZE = 3072
const RING_SIZE = 256
const STATUS_MAX = 96
const ERROR_MAX = 96
const MAX_BLENDSHAPES = 64

const STATUS_OFFSET = 32
const ERROR_OFFSET = STATUS_OFFSET + STATUS_MAX

const FRAME_TIMESTAMP_OFFSET = 0
const FRAME_HEAD_ORIGIN_OFFSET = 8
const FRAME_HEAD_QUAT_OFFSET = 20
const FRAME_HEAD_MISSING_OFFSET = 36
const FRAME_HAND_LEFT_ORIGIN_OFFSET = 40
const FRAME_HAND_LEFT_ROT_OFFSET = 52
const FRAME_HAND_LEFT_SCORE_OFFSET = 88
const FRAME_HAND_RIGHT_ORIGIN_OFFSET = 92
const FRAME_HAND_RIGHT_ROT_OFFSET = 104
const FRAME_HAND_RIGHT_SCORE_OFFSET = 140
const FRAME_HAND_LANDMARKS_LEFT_OFFSET = 144
const FRAME_HAND_LANDMARKS_RIGHT_OFFSET = 396
const FRAME_BLEND_COUNT_OFFSET = 648
const FRAME_BLEND_ENTRIES_OFFSET = 652

const BLEND_ENTRY_SIZE = 36
const BLEND_NAME_SIZE = 31

var _path : String
var _last_sequence : int = 0
var _last_status : String = ""
var _last_error : String = ""

## Convert a length-prefixed byte field into a UTF-8 string, trimming
## any embedded nulls/spaces so Godot 4.6+ doesn't warn on NUL bytes.
func _bytes_to_string(bytes: PackedByteArray, length: int) -> String:
	if length <= 0 or bytes.size() == 0:
		return ""
	var end: int = mini(length, bytes.size())
	# Stop at first NUL byte, if any.
	for i in range(end):
		if bytes[i] == 0:
			end = i
			break
	# Trim trailing NULs/spaces.
	while end > 0 and (bytes[end - 1] == 0 or bytes[end - 1] == 0x20):
		end -= 1
	if end <= 0:
		return ""
	return bytes.slice(0, end).get_string_from_utf8()

func _init(path : String):
	_path = path

func _open_file() -> FileAccess:
	if not FileAccess.file_exists(_path):
		return null
	return FileAccess.open(_path, FileAccess.READ)

func _read_header_from_file(file: FileAccess) -> Dictionary:
	if file == null:
		return {}

	file.seek(0)
	var header_bytes = file.get_buffer(HEADER_SIZE)
	if header_bytes.size() < HEADER_SIZE:
		return {}

	var buf := StreamPeerBuffer.new()
	buf.big_endian = false
	buf.data_array = header_bytes

	var magic = ""
	for i in range(4):
		magic += char(buf.get_u8())
	if magic != MAGIC:
		return {}

	var version = buf.get_u32()
	var frame_size = buf.get_u32()
	var ring_size = buf.get_u32()
	var write_index = buf.get_u32()
	var sequence = buf.get_u32()
	var status_len = buf.get_u32()
	var error_len = buf.get_u32()
	status_len = min(status_len, STATUS_MAX)
	error_len = min(error_len, ERROR_MAX)

	# Status
	buf.seek(STATUS_OFFSET)
	var status_bytes : PackedByteArray = buf.get_data(STATUS_MAX)[1]
	var status_str = ""
	if status_len > 0:
		status_str = _bytes_to_string(status_bytes, status_len)

	# Error
	buf.seek(ERROR_OFFSET)
	var error_bytes : PackedByteArray = buf.get_data(ERROR_MAX)[1]
	var error_str = ""
	if error_len > 0:
		error_str = _bytes_to_string(error_bytes, error_len)

	return {
		"version": version,
		"frame_size": frame_size,
		"ring_size": ring_size,
		"write_index": write_index,
		"sequence": sequence,
		"status": status_str,
		"error": error_str
	}

func read_status_packet() -> Dictionary:
	var file = _open_file()
	var header = _read_header_from_file(file)
	if file:
		file.close()
	if header == {}:
		return {}

	var status = header["status"]
	var error = header["error"]
	if error != "" and error != _last_error:
		_last_error = error
		return { "error": error }
	if status != "" and status != _last_status:
		_last_status = status
		return { "status": status }

	return {}

func read_latest_frame() -> Dictionary:
	var file = _open_file()
	var header = _read_header_from_file(file)
	if header == {}:
		if file:
			file.close()
		return {}

	var frame_size = int(header["frame_size"])
	var ring_size = int(header["ring_size"])
	var write_index = int(header["write_index"])
	var sequence = int(header["sequence"])

	if frame_size != FRAME_SIZE or ring_size != RING_SIZE:
		return {}

	if sequence == _last_sequence:
		return {}

	# Compute dropped frames.
	var dropped = sequence - _last_sequence - 1
	if _last_sequence == 0:
		dropped = 0
	_last_sequence = sequence

	var frame_offset = HEADER_SIZE + (write_index * FRAME_SIZE)
	file.seek(frame_offset)
	var frame_bytes = file.get_buffer(FRAME_SIZE)
	if file:
		file.close()
	if frame_bytes.size() < FRAME_SIZE:
		return {}

	var buf := StreamPeerBuffer.new()
	buf.big_endian = false
	buf.data_array = frame_bytes

	# Parse frame.
	var timestamp_ms = buf.get_u64()
	var head_origin = [
		buf.get_float(),
		buf.get_float(),
		buf.get_float()
	]
	var head_quat = [
		buf.get_float(),
		buf.get_float(),
		buf.get_float(),
		buf.get_float()
	]
	var head_missing_time = buf.get_float()

	var hand_left_origin = [
		buf.get_float(),
		buf.get_float(),
		buf.get_float()
	]
	var hand_left_rotation = [
		[buf.get_float(), buf.get_float(), buf.get_float()],
		[buf.get_float(), buf.get_float(), buf.get_float()],
		[buf.get_float(), buf.get_float(), buf.get_float()]
	]
	var hand_left_score = buf.get_float()

	var hand_right_origin = [
		buf.get_float(),
		buf.get_float(),
		buf.get_float()
	]
	var hand_right_rotation = [
		[buf.get_float(), buf.get_float(), buf.get_float()],
		[buf.get_float(), buf.get_float(), buf.get_float()],
		[buf.get_float(), buf.get_float(), buf.get_float()]
	]
	var hand_right_score = buf.get_float()

	var hand_landmarks_left : Array = []
	for i in range(21):
		hand_landmarks_left.append([
			buf.get_float(),
			buf.get_float(),
			buf.get_float()
		])

	var hand_landmarks_right : Array = []
	for i in range(21):
		hand_landmarks_right.append([
			buf.get_float(),
			buf.get_float(),
			buf.get_float()
		])

	var blend_count = buf.get_u32()
	blend_count = min(blend_count, MAX_BLENDSHAPES)
	var blendshapes : Dictionary = {}
	for i in range(MAX_BLENDSHAPES):
		var name_len = buf.get_u8()
		var name_bytes : PackedByteArray = buf.get_data(BLEND_NAME_SIZE)[1]
		var value = buf.get_float()
		if i < blend_count and name_len > 0:
			var name_str = _bytes_to_string(name_bytes, min(name_len, BLEND_NAME_SIZE))
			blendshapes[name_str] = value

	var parsed_data = {
		"timestamp_ms": timestamp_ms,
		"head_origin": head_origin,
		"head_quat": head_quat,
		"head_missing_time": head_missing_time,
		"hand_left_origin": hand_left_origin,
		"hand_left_rotation": hand_left_rotation,
		"hand_left_score": hand_left_score,
		"hand_right_origin": hand_right_origin,
		"hand_right_rotation": hand_right_rotation,
		"hand_right_score": hand_right_score,
		"hand_landmarks_left": hand_landmarks_left,
		"hand_landmarks_right": hand_landmarks_right,
		"blendshapes": blendshapes,
		"dropped_frames": dropped
	}

	return parsed_data
