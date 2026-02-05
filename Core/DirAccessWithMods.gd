extends RefCounted
class_name DirAccessWithMods

# List of every filename
static var pack_files_added : PackedStringArray = []
static var pack_directories_added : PackedStringArray = []

static func add_zip(zip_path : String):
	
	var zr : ZIPReader = ZIPReader.new()
	if zr.open(zip_path) != OK:
		push_error("Bad zip file: ", zip_path)
		return
	
	# Add all files to our manifest.
	var zip_files = zr.get_files()
	for filename_in_zip in zip_files:
		var full_resource_path : String = "res://".path_join(filename_in_zip)
		var dir_path : String = full_resource_path.get_base_dir()
		pack_files_added.append(full_resource_path)
		
		if not dir_path in pack_directories_added:
			pack_directories_added.append(dir_path)
		
	
	ProjectSettings.load_resource_pack(zip_path, false)

static func get_file_list(path):

	var out_list = []

	var paths_to_search = []

	if path.is_absolute_path():
		paths_to_search.append(path)
	else:
		var _base_dir = OS.get_executable_path().get_base_dir()
		if OS.has_feature("macos") and _base_dir.ends_with("Contents/MacOS"):
			_base_dir = _base_dir.get_base_dir().get_base_dir().get_base_dir()
		paths_to_search.append(_base_dir.path_join(path))
		paths_to_search.append("res://".path_join(path))

	for path_to_search in paths_to_search:
	
		var dir = DirAccess.open(path_to_search)
		if dir:
			dir.list_dir_begin()
			var file_name = dir.get_next()
			while file_name != "":
					
				# Filter out directories.
				if not dir.current_is_dir():
					out_list.append(file_name)

				file_name = dir.get_next()
	
	# Add all files from ZIPs or PCKs.
	for pack_file in pack_files_added:
		if pack_file.get_base_dir() == path:
			out_list.append(pack_file)

	return out_list
	
static func get_directory_list(path):

	var out_list = []
	
	var dir = DirAccess.open(path)
	if dir:
		dir.list_dir_begin()
		var file_name = dir.get_next()
		while file_name != "":
				
			# Filter out normal files.
			if dir.current_is_dir():
				out_list.append(file_name)

			file_name = dir.get_next()

	# Add all directories from ZIPs or PCKs.
	for pack_dir in pack_directories_added:
		if pack_dir.get_base_dir() == path:
			out_list.append(pack_dir)

	return out_list
