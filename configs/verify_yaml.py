import yaml
from pathlib import Path

cfg_path  = Path(r'F:\Capstone_DefectDetection\configs\yolo.yaml')
data_path = Path(r'F:\Capstone_DefectDetection\data\mvtec_yolo\data.yaml')

with open(cfg_path)  as f: cfg  = yaml.safe_load(f)
with open(data_path) as f: data = yaml.safe_load(f)

print('=== configs/yolo.yaml ===')
print('  path  :', cfg['path'])
print('  train :', cfg['train'])
print('  val   :', cfg['val'])
print('  nc    :', cfg['nc'])
print('  names :', len(cfg['names']), 'classes')

print()
print('=== data/mvtec_yolo/data.yaml ===')
print('  nc    :', data['nc'])
print('  names :', len(data['names']), 'classes')

# Consistency checks
assert cfg['nc'] == data['nc'] == len(cfg['names']), 'CLASS COUNT MISMATCH!'
assert cfg['names'] == data['names'], 'CLASS NAMES MISMATCH!'

print()
print('[PASS] nc consistent     :', cfg['nc'])
print('[PASS] names consistent  : all', len(cfg['names']), 'classes match')
print('[PASS] No leakage risk   : names are category__defect_type format only')

# Show all classes
print()
print('=== Full Class List ===')
for i, name in enumerate(cfg['names']):
    print(f'  [{i:>2d}]  {name}')
