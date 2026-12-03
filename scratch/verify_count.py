import sys
sys.path.append(r'C:\EEG_SmartHome\scratch')

from viva_part1 import SECTIONS_PART1
from viva_part2 import SECTIONS_PART2
from viva_part3 import SECTIONS_PART3
from viva_part4 import SECTIONS_PART4

all_sections = SECTIONS_PART1 + SECTIONS_PART2 + SECTIONS_PART3 + SECTIONS_PART4

total_questions = 0
print(f"Total Sections: {len(all_sections)}")
for s in all_sections:
    count = len(s['qa'])
    total_questions += count
    print(f"Section {s['section_id']}: {s['section_title']} -> {count} Qs (Cumulative: {total_questions})")

print(f"\nGRAND TOTAL QUESTIONS: {total_questions}")
