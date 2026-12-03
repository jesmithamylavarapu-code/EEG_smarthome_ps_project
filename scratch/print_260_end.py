with open(r'C:\EEG_SmartHome\scratch\full_user_prompt_untruncated.txt', 'r', encoding='utf-8') as f:
    lines = [l.strip() for l in f if l.strip()]

record = False
for line in lines:
    if '260.' in line:
        record = True
    if record:
        print(line)
