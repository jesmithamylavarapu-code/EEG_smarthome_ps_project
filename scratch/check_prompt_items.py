import re

with open(r'C:\EEG_SmartHome\scratch\full_user_prompt_untruncated.txt', 'r', encoding='utf-8') as f:
    prompt_lines = [l.strip() for l in f if l.strip()]

pattern = re.compile(r'^(\d+)\.\s+(.*)')
items = []
for l in prompt_lines:
    m = pattern.match(l)
    if m:
        num = int(m.group(1))
        title = m.group(2)
        items.append((num, title))

print(f"Total numbered items in user prompt: {len(items)}")
for i in range(len(items)):
    num, text = items[i]
    if i < 20 or i > len(items) - 20:
        print(f"{num}: {text}")
