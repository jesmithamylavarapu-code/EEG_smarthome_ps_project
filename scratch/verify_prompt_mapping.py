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

sections = []
questions = []

# Known section names
section_names = [
    "Basic Project Questions",
    "Problem Statement and Existing System",
    "Brain-Computer Interface (BCI)",
    "P300-Based Appliance Control",
    "EEG Dataset and Preprocessing",
    "Deep Learning and Model Questions",
    "Model Accuracy and Evaluation",
    "EEG-to-Text / Imagined Speech Module",
    "EEG-to-Image Module",
    "Voice Control and Audio Feedback",
    "Smart-Home Features and Emergency Assistance",
    "System Architecture and Workflow",
    "Technologies and Programming Languages",
    "Deployment, GitHub, and Hosting",
    "Testing and Debugging",
    "Security, Privacy, and Reliability",
    "Limitations and Future Enhancements",
    "Individual Contribution and Teamwork",
    "Challenging Reviewer Questions"
]

current_sec = None
for num, text in items:
    is_sec = False
    for sname in section_names:
        if sname.lower() in text.lower():
            current_sec = (num, text)
            sections.append(current_sec)
            is_sec = True
            break
    if not is_sec:
        questions.append((num, text, current_sec[1] if current_sec else "Unknown"))

print(f"Total sections identified: {len(sections)}")
print(f"Total questions identified: {len(questions)}")
print(f"First question: {questions[0]}")
print(f"Last question: {questions[-1]}")
