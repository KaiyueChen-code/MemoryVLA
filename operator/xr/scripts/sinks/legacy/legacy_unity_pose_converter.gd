class_name LegacyUnityPoseConverter
extends RefCounted
## Converts Godot/OpenXR play-space poses into the Unity left-handed frame
## used by quest_xyz_final_version.apk (MainDataRecorder + OVRPlugin).
##
## Godot/OpenXR (RH, Y-up, Z-back) and Unity/OVR (LH, Y-up, Z-forward) share
## X-right and Y-up; only Z is negated. The similarity transform is:
##   T_unity = M @ T_godot @ M,  M = diag(1, 1, -1)
##
## Reference: SpatialMP4 visualize_rerun_quest.py godot_transform_to_unity().


var _unity_flip := Basis.from_scale(Vector3(1.0, 1.0, -1.0))


static func godot_transform_to_unity(transform_godot: Transform3D) -> Transform3D:
	var m := Basis.from_scale(Vector3(1.0, 1.0, -1.0))
	return Transform3D(m * transform_godot.basis * m, m * transform_godot.origin)


static func pose_dict_from_godot_transform(transform_godot: Transform3D) -> Dictionary:
	var transform_unity := godot_transform_to_unity(transform_godot)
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
