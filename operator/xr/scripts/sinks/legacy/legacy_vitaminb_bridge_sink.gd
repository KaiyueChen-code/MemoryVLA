class_name LegacyVitaminBBridgeSink
extends SensorSink
## Compatibility bridge for the original ViTaMIn-B Quest APK protocol.
##
## The Ubuntu recorder connects through adb forward:
##   adb forward tcp:7777 tcp:7777
##   adb forward tcp:50010 tcp:50010
##
## Port 7777 streams newline-delimited JSON pose packets with the exact top
## level fields expected by Data_collection/.../00_get_data.py. Port 50010
## accepts demo_control JSON messages and emits signals for the app lifecycle.
##
## Pose streaming reads XR nodes directly on every pump() tick so the PC
## recorder receives head/controller trajectories even before MP4 capture starts.
## Poses are converted from Godot/OpenXR (RH) to Unity/OVR (LH) before send so
## downstream convert_quest_poses.py and the old ViTaMIn-B pipeline stay compatible.

signal demo_control_received(demo_id: int, action: String)
signal fps_update_received(camera_fps: Dictionary, pose_fps: float)

const DEFAULT_POSE_PORT := 7777
const DEFAULT_CONTROL_PORT := 50010
const MAX_CONTROL_READ_BYTES := 65536
const DEFAULT_POSE_HZ := 72.0

var pose_port := DEFAULT_POSE_PORT
var control_port := DEFAULT_CONTROL_PORT
var pose_sample_hz := DEFAULT_POSE_HZ

var _pose_server := TCPServer.new()
var _control_server := TCPServer.new()
var _pose_clients: Array[StreamPeerTCP] = []
var _control_clients: Array = []

var _hmd_camera: XRCamera3D
var _left_controller: XRController3D
var _right_controller: XRController3D

var _last_head: Transform3D = Transform3D.IDENTITY
var _last_left_wrist: Transform3D = Transform3D.IDENTITY
var _last_right_wrist: Transform3D = Transform3D.IDENTITY
var _has_head := false
var _has_left_wrist := false
var _has_right_wrist := false
var _pose_accum := 0.0
var _packets_sent := 0
var _tracking_recentered := false
var _valid_head_frames := 0

var _unity_flip := Basis.from_scale(Vector3(1.0, 1.0, -1.0))


static func _float_is_finite(value: float) -> bool:
	return not is_nan(value) and not is_inf(value)


static func _transform_is_valid(transform: Transform3D) -> bool:
	var p := transform.origin
	if not (_float_is_finite(p.x) and _float_is_finite(p.y) and _float_is_finite(p.z)):
		return false
	var q := transform.basis.get_rotation_quaternion()
	return (
		_float_is_finite(q.w)
		and _float_is_finite(q.x)
		and _float_is_finite(q.y)
		and _float_is_finite(q.z)
	)


func accepted_frame_types() -> Array:
	# Pose streaming is handled directly from XR nodes in pump().
	return []


func configure_xr_nodes(
	hmd_camera: XRCamera3D,
	left_controller: XRController3D,
	right_controller: XRController3D
) -> void:
	_hmd_camera = hmd_camera
	_left_controller = left_controller
	_right_controller = right_controller


func start(options: Dictionary = {}) -> bool:
	pose_port = int(options.get("legacy_pose_port", pose_port))
	control_port = int(options.get("legacy_control_port", control_port))
	pose_sample_hz = float(options.get("legacy_pose_hz", pose_sample_hz))
	var pose_ok := _listen(_pose_server, pose_port, "pose")
	var control_ok := _listen(_control_server, control_port, "control")
	return pose_ok or control_ok


func stop() -> Dictionary:
	for peer in _pose_clients:
		peer.disconnect_from_host()
	_pose_clients.clear()
	for client in _control_clients:
		var peer := client.get("peer") as StreamPeerTCP
		if peer != null:
			peer.disconnect_from_host()
	_control_clients.clear()
	_pose_server.stop()
	_control_server.stop()
	return {}


func pump(delta: float = 0.0) -> void:
	_accept_pending_connections()
	_poll_pose_clients()
	_poll_control_clients()
	_sample_and_broadcast_xr(delta)


func on_frame(_frame: SensorFrame) -> Variant:
	return null


func health() -> Dictionary:
	return {
		"pose_port": pose_port,
		"control_port": control_port,
		"pose_clients": _pose_clients.size(),
		"control_clients": _control_clients.size(),
		"packets_sent": _packets_sent,
		"has_head": _has_head,
		"has_left_wrist": _has_left_wrist,
		"has_right_wrist": _has_right_wrist,
	}


func policy() -> Dictionary:
	return {
		"ordering": "latest_pose",
		"durability": "tcp_stream",
		"drop_policy": "disconnect_failed_client",
	}


func _listen(server: TCPServer, port: int, label: String) -> bool:
	if server.is_listening():
		return true
	var err := server.listen(port, "*")
	if err != OK:
		push_warning("LegacyVitaminBBridgeSink: failed to listen on %s port %d err=%d" % [label, port, err])
		return false
	print("Legacy ViTaMIn-B %s server listening on tcp:%d" % [label, port])
	return true


func _accept_pending_connections() -> void:
	while _pose_server.is_connection_available():
		var peer := _pose_server.take_connection()
		if peer != null:
			peer.set_no_delay(true)
			_pose_clients.append(peer)
			print("Legacy ViTaMIn-B pose client connected")
			_refresh_xr_transforms()
			if _has_head:
				_broadcast_pose_packet()
	while _control_server.is_connection_available():
		var peer := _control_server.take_connection()
		if peer != null:
			peer.set_no_delay(true)
			_control_clients.append({"peer": peer, "buffer": ""})
			print("Legacy ViTaMIn-B control client connected")


func _poll_pose_clients() -> void:
	for index in range(_pose_clients.size() - 1, -1, -1):
		var peer := _pose_clients[index]
		peer.poll()
		if peer.get_status() != StreamPeerTCP.STATUS_CONNECTED:
			_pose_clients.remove_at(index)


func _poll_control_clients() -> void:
	for index in range(_control_clients.size() - 1, -1, -1):
		var client: Dictionary = _control_clients[index]
		var peer := client.get("peer") as StreamPeerTCP
		if peer == null:
			_control_clients.remove_at(index)
			continue
		peer.poll()
		if peer.get_status() != StreamPeerTCP.STATUS_CONNECTED:
			_control_clients.remove_at(index)
			continue
		var available := peer.get_available_bytes()
		if available <= 0:
			continue
		var chunk := peer.get_utf8_string(mini(available, MAX_CONTROL_READ_BYTES))
		client["buffer"] = str(client.get("buffer", "")) + chunk
		_drain_control_lines(client)
		_control_clients[index] = client


func _drain_control_lines(client: Dictionary) -> void:
	var buffer := str(client.get("buffer", ""))
	while buffer.find("\n") >= 0:
		var newline := buffer.find("\n")
		var line := buffer.substr(0, newline).strip_edges()
		buffer = buffer.substr(newline + 1)
		if not line.is_empty():
			_handle_control_line(line)
	client["buffer"] = buffer


func _handle_control_line(line: String) -> void:
	var parsed: Variant = JSON.parse_string(line)
	if typeof(parsed) != TYPE_DICTIONARY:
		push_warning("LegacyVitaminBBridgeSink: invalid control JSON: %s" % line)
		return
	var payload := parsed as Dictionary
	match str(payload.get("type", "")):
		"demo_control":
			var action := str(payload.get("action", ""))
			if action in ["start", "stop"]:
				demo_control_received.emit(int(payload.get("demo_id", 0)), action)
		"fps_update":
			var camera_fps := payload.get("camera_fps", {})
			if typeof(camera_fps) != TYPE_DICTIONARY:
				camera_fps = {}
			fps_update_received.emit(camera_fps as Dictionary, float(payload.get("pose_fps", 0.0)))


func _sample_and_broadcast_xr(delta: float) -> void:
	if _pose_clients.is_empty():
		return
	_pose_accum += delta
	var interval: float = 1.0 / maxf(pose_sample_hz, 1.0)
	while _pose_accum >= interval:
		_pose_accum -= interval
		_refresh_xr_transforms()
		if _has_head:
			_broadcast_pose_packet()


func _refresh_xr_transforms() -> void:
	if _hmd_camera != null:
		var head := _hmd_camera.global_transform
		if _transform_is_valid(head):
			_last_head = head
			_has_head = true
			_valid_head_frames += 1
			_maybe_recenter_tracking_origin()
		else:
			_has_head = false

	if _left_controller != null and _left_controller.get_is_active():
		var left := _left_controller.global_transform
		if _left_controller.get_has_tracking_data() and _transform_is_valid(left):
			_last_left_wrist = left
			_has_left_wrist = true
		else:
			_has_left_wrist = false

	if _right_controller != null and _right_controller.get_is_active():
		var right := _right_controller.global_transform
		if _right_controller.get_has_tracking_data() and _transform_is_valid(right):
			_last_right_wrist = right
			_has_right_wrist = true
		else:
			_has_right_wrist = false


func _maybe_recenter_tracking_origin() -> void:
	# quest_xyz_final_version.apk calls OVRPlugin.RecenterTrackingOrigin on start.
	# Wait for a few valid head frames so OpenXR tracking is stable first.
	if _tracking_recentered or _hmd_camera == null or _valid_head_frames < 3:
		return
	if XRServer.get_primary_interface() == null:
		return
	XRServer.center_on_hmd(XRServer.RESET_BUT_KEEP_TILT, false)
	_tracking_recentered = true
	_valid_head_frames = 0
	print("Legacy ViTaMIn-B bridge recentered tracking origin (OVR-compatible)")


func _godot_transform_to_unity(transform_godot: Transform3D) -> Transform3D:
	var m := _unity_flip
	return Transform3D(m * transform_godot.basis * m, m * transform_godot.origin)


func _pose_dict_from_godot_transform(transform_godot: Transform3D) -> Dictionary:
	# Inlined here on purpose: class_name static calls on RefCounted helpers can
	# resolve to null in exported Android builds, which JSON.stringify encodes as
	# {"head_pose": null, ...}.
	var transform_unity := _godot_transform_to_unity(transform_godot)
	var p := transform_unity.origin
	var q := transform_unity.basis.get_rotation_quaternion()
	return {
		"position": {
			"x": p.x,
			"y": p.y,
			"z": p.z,
		},
		"rotation": {
			"w": q.w,
			"x": q.x,
			"y": q.y,
			"z": q.z,
		},
	}


func _broadcast_pose_packet() -> void:
	if _pose_clients.is_empty() or not _has_head:
		return
	if not _transform_is_valid(_last_head):
		return
	var packet := {
		# Match quest_xyz_final_version.apk CompletePoseData JSON (Unity LH).
		"head_pose": _pose_dict_from_godot_transform(_last_head),
		"left_wrist": _pose_dict_from_godot_transform(
			_last_left_wrist if _has_left_wrist else _last_head
		),
		"right_wrist": _pose_dict_from_godot_transform(
			_last_right_wrist if _has_right_wrist else _last_head
		),
		"timestamp": Time.get_unix_time_from_system(),
	}
	var bytes := (JSON.stringify(packet) + "\n").to_utf8_buffer()
	for index in range(_pose_clients.size() - 1, -1, -1):
		var peer := _pose_clients[index]
		peer.poll()
		if peer.get_status() != StreamPeerTCP.STATUS_CONNECTED:
			_pose_clients.remove_at(index)
			continue
		if peer.put_data(bytes) != OK:
			peer.disconnect_from_host()
			_pose_clients.remove_at(index)
			continue
	_packets_sent += 1
