import os

# Check PDF page count by reading trailer or xref
with open(r"C:\EEG_SmartHome\NeuroHome_Comprehensive_Viva_Guide.pdf", "rb") as f:
    content = f.read()

import re
pages = re.findall(rb"/Type\s*/Page\b", content)
print(f"Total Pages detected in PDF: {len(pages)}")
print(f"File Size: {len(content) / 1024:.2f} KB")
