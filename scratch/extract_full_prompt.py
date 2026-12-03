import json

transcript_path = r"C:\Users\jesmi\.gemini\antigravity\brain\b9b12dae-6b47-480a-8373-ff2eb02fdfde\.system_generated\logs\transcript_full.jsonl"
out_path = r"C:\EEG_SmartHome\scratch\full_user_prompt_untruncated.txt"

with open(transcript_path, 'r', encoding='utf-8') as f:
    for line in f:
        try:
            obj = json.loads(line)
            content = obj.get('content', '')
            if isinstance(content, str) and 'NeuroHome Project Review' in content:
                with open(out_path, 'w', encoding='utf-8') as out:
                    out.write(content)
                print("Successfully extracted untruncated prompt! Length:", len(content))
                break
        except Exception as e:
            continue
