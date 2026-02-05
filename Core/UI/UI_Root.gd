extends Control

@export var controller : ModelController
@export var camera_boom : Node3D

@export var camera_rotation_scale : float = 0.5
@export var camera_pan_scale : float = 0.001
@export var camera_zoom_scale : float = 0.2
@export var camera_drag_buttons : PackedInt32Array = [
	MOUSE_BUTTON_MIDDLE,
	MOUSE_BUTTON_RIGHT
]
@export var camera_pan_modifier_keys : PackedInt32Array = [KEY_SHIFT]

var dragging_camera = false

func _get_root():
	return get_node("../..")

func _process(_delta):
	# TODO: Use this technique to get mouse info when cursor is outside window.
	# TODO: Test it on Windows and maybe Mac.
	#print(Vector2(get_viewport().get_position()) + get_viewport().get_mouse_position())
	pass

func _on_files_dropped(files):
	var app_root = _get_root()
	for file_path in files:
		if not (file_path is String):
			continue
		var extension = file_path.get_extension().to_lower()
		if extension == "vrm":
			app_root.load_vrm(file_path)
		elif extension == "json":
			app_root.load_settings(file_path)
		else:
			push_warning("Dropped file type not supported yet: " + file_path)

func _is_camera_drag_button(button_index: int) -> bool:
	for configured_button in camera_drag_buttons:
		if configured_button == button_index:
			return true
	return false

func _is_pan_modifier_active() -> bool:
	for keycode in camera_pan_modifier_keys:
		if Input.is_key_pressed(keycode):
			return true
	return false

func _reset_window_title():
	var full_title = ProjectSettings.get_setting("application/config/name")

	DisplayServer.window_set_title(
		full_title)

# Called when the node enters the scene tree for the first time.
func _ready():
	_reset_window_title()

	# On macOS, the menu is in the native system menu bar, so collapse the
	# in-app menu bar visually. We can't set visible=false because that would
	# also hide the MenuBar children and prevent native menu promotion.
	if OS.has_feature("macos"):
		$ColorRect.custom_minimum_size = Vector2(0, 0)
		$ColorRect.size = Vector2($ColorRect.size.x, 0)
		$ColorRect.color = Color(0, 0, 0, 0)

	set_process_unhandled_input(true)

	get_viewport().files_dropped.connect(_on_files_dropped)

func _on_vrm_load_file_dialog_file_selected(path):
	_get_root().load_vrm(path)

#func _input(event):
#	print("Normal input: ", event)
#	if event is InputEventKey:
#		if event.pressed:
#			if event.keycode == KEY_ESCAPE:
#				if not event.is_echo():
#					visible = !visible
#
#func _unhandled_input(event):
#	print("UNHANDLED: ", event)

func _gui_input(event):

	if event is InputEventMouseButton:
		if _is_camera_drag_button(event.button_index):
			if event.pressed:
				dragging_camera = true
			else:
				dragging_camera = false
			get_viewport().set_input_as_handled()
		
		if event.pressed:
			if event.button_index == MOUSE_BUTTON_WHEEL_UP:
				camera_boom.zoom_camera(camera_zoom_scale)
				get_viewport().set_input_as_handled()
			if event.button_index == MOUSE_BUTTON_WHEEL_DOWN:
				camera_boom.zoom_camera(-camera_zoom_scale)
				get_viewport().set_input_as_handled()

	if event is InputEventMouseMotion:
		if dragging_camera:
			if _is_pan_modifier_active():
				
				# Pan camera.
				camera_boom.pan_camera(
					-event.relative.x * camera_pan_scale,
					event.relative.y * camera_pan_scale)
			else:
			
				# Rotate camera.
				camera_boom.rotate_camera_relative(
					-event.relative.y * camera_rotation_scale,
					-event.relative.x * camera_rotation_scale)
					



func _on_resized():
	# Go through all our sub-windows and make sure they don't slide off the edge
	# of the screen.
	for child in get_children():
		if child is BasicSubWindow:
			child._ensure_window_visibility()


# -----------------------------------------------------------------------------
# Menus

func _on_help_id_pressed(id):
	if id == 1:
		$HelpAboutWindow.show_window()
	if id == 0:
		$HelpControlsWindow.show_window()

func _on_file_id_pressed(id):

	# Load VRM
	if id == 0:
		$VRMFileLoadDialog.size = get_window().size / 2
		$VRMFileLoadDialog.position = get_window().size / 4
		$VRMFileLoadDialog.show()

	# Quit
	if id == 1:
		get_tree().quit()
		
	# Save settings.
	if id == 3:
		$SettingsSaveDialog.size = get_window().size / 2
		$SettingsSaveDialog.position = get_window().size / 4
		$SettingsSaveDialog.show()
	
	# Load settings.
	if id == 4:
		$SettingsLoadDialog.size = get_window().size / 2
		$SettingsLoadDialog.position = get_window().size / 4
		$SettingsLoadDialog.show()

func _on_settings_id_pressed(id):
	if id == 0:
		%SettingsWindow_General.show_window()
	if id == 1:
		%SettingsWindow_Colliders.show_window()
	if id == 2:
		%SettingsWindow_Sound.show_window()
	if id == 3:
		%SettingsWindow_Scene.show_window()
	if id == 4:
		%SettingsWindow_Window.show_window()

func _on_mods_id_pressed(id):
	if id == 0:
		%ModsWindow.show_window()
	if id == 1:
		%ChannelEvents.show_window()

func _on_settings_save_dialog_file_selected(path):
	_get_root().save_settings(path)

func _on_settings_load_dialog_file_selected(path):
	_get_root().load_settings(path)
