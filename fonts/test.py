from font_builder import list_available_families

list_available_families()

from fontTools.ttLib import TTFont
font = TTFont("font_dir/Archivo/ARCHIVO.ttf")
for record in font["name"].names:
    print(record.string.decode("utf-8"))