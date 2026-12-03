import sys
sys.path.append(r'C:\EEG_SmartHome\scratch')

from viva_part2 import SECTIONS_PART2
from viva_part3 import SECTIONS_PART3

print("Checking viva_part2 for TCFNet:")
for s in SECTIONS_PART2:
    for q, a in s['qa']:
        if 'tcf' in q.lower() or 'tcn' in q.lower() or 'pyra' in q.lower():
            print("Found in p2:", q)

print("Checking viva_part3 for locally:")
for s in SECTIONS_PART3:
    for q, a in s['qa']:
        if 'locally' in q.lower() or 'cloud' in q.lower():
            print("Found in p3:", q)
