import re

with open(r'C:\EEG_SmartHome\scratch\full_user_prompt_untruncated.txt', 'r', encoding='utf-8') as f:
    text = f.read()

lines = [l.strip() for l in text.split('\n') if l.strip()]

questions = []
sections = []

q_pattern = re.compile(r'^(\d+)\.\s+(.*)')

for line in lines:
    m = q_pattern.match(line)
    if m:
        num = int(m.group(1))
        q_text = m.group(2)
        # Check if it's a section header or a question
        # In the prompt, section headers were also numbered e.g. "1. Basic Project Questions", "17. Problem Statement...", or questions e.g. "2. What is the title of your project?"
        questions.append((num, line))

print(f"Total numbered lines found: {len(questions)}")
print("First 10:")
for q in questions[:10]:
    print(q)
print("Questions around 250-270:")
for q in questions:
    if 255 <= q[0] <= 275:
        print(q)
print("Last 15:")
for q in questions[-15:]:
    print(q)
