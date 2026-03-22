import subprocess
import json
from pathlib import Path

fonts_conf = Path('fonts/font.conf')
result = subprocess.run(['fc-list', ':', 'family', 'file'],
                       env={'FONTCONFIG_FILE': str(fonts_conf)},
                       capture_output=True, text=True)

mapping = {}
for line in result.stdout.strip().split('\n'):
    if ':' in line:
        parts = line.split(':')
        file_path = parts[0].strip()
        family = parts[1].strip().split(',')[0]
        mapping[Path(file_path).parent.name] = family

print(json.dumps(mapping, indent=2))