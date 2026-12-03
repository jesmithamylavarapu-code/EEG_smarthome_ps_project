import sys
sys.path.append(r'C:\EEG_SmartHome\scratch')

from viva_part1 import SECTIONS_PART1
from viva_part2 import SECTIONS_PART2
from viva_part3 import SECTIONS_PART3
from viva_part4 import SECTIONS_PART4

all_sections = SECTIONS_PART1 + SECTIONS_PART2 + SECTIONS_PART3 + SECTIONS_PART4

with open(r'C:\EEG_SmartHome\scratch\full_user_prompt_untruncated.txt', 'r', encoding='utf-8') as f:
    prompt_lines = [l.strip() for l in f if l.strip()]

# Let's see prompt questions vs our list
print("All sections and their first questions:")
q_idx = 1
for s in all_sections:
    for q, a in s['qa']:
        if q_idx <= 10 or q_idx >= 315:
            print(f"[{q_idx}] {q[:60]}")
        q_idx += 1
