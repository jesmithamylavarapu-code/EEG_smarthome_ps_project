with open(r'C:\EEG_SmartHome\scratch\full_user_prompt.txt', 'r', encoding='utf-8') as f:
    text = f.read()

lines = text.split('\n')
start = False
for i, line in enumerate(lines):
    if '255.' in line:
        start = True
    if start:
        print(line)
