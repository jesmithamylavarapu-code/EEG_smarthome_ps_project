import sys
sys.path.append(r'C:\EEG_SmartHome\scratch')

from viva_part1 import SECTIONS_PART1
from viva_part2 import SECTIONS_PART2
from viva_part3 import SECTIONS_PART3
from viva_part4 import SECTIONS_PART4

all_sections = SECTIONS_PART1 + SECTIONS_PART2 + SECTIONS_PART3 + SECTIONS_PART4

with open(r'C:\EEG_SmartHome\scratch\full_user_prompt_untruncated.txt', 'r', encoding='utf-8') as f:
    prompt_lines = [l.strip() for l in f if l.strip()]

import re
pattern = re.compile(r'^(\d+)\.\s+(.*)')
prompt_q = []
for l in prompt_lines:
    m = pattern.match(l)
    if m:
        num = int(m.group(1))
        title = m.group(2)
        prompt_q.append((num, title))

our_q = []
for s in all_sections:
    for q, a in s['qa']:
        our_q.append(q)

print(f"Total in our parts: {len(our_q)}")
print(f"Total numbered in prompt: {len(prompt_q)}")

# Check matching
matched = 0
unmatched_prompt = []
for num, pt in prompt_q:
    # check if pt matches any our_q
    found = False
    for oq in our_q:
        if pt.lower() in oq.lower() or oq.lower() in pt.lower():
            found = True
            break
    if found:
        matched += 1
    else:
        unmatched_prompt.append((num, pt))

print(f"Matched: {matched}")
print(f"Unmatched in prompt ({len(unmatched_prompt)}):")
for u in unmatched_prompt:
    print(u)
