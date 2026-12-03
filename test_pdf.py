from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

pdf_path = Path(__file__).parent / "data/feature_engineering.pdf"

loader = PyPDFLoader(pdf_path)
docs = loader.load()

print(f"Total pages loaded: {len(docs)}")
print("Page 1 metadata:", docs[0].metadata)
print("Page 1 text preview:\n", docs[0].page_content[:500])


# Response in Terminal
'''
Total pages loaded: 18
Page 1 metadata: {'producer': 'Microsoft® Word for Microsoft 365', 'creator': 'Microsoft® Word for Microsoft 365', 'creationdate': '2026-07-04T06:30:43+05:00', 'author': 'Sagar Chhabriya', 'moddate': '2026-07-04T06:30:43+05:00', 'source': '/Volumes/Coding Work Place/ragbot/data/feature_engineering.pdf', 'total_pages': 18, 'page': 0, 'page_label': '1'}
Page 1 text preview:
 AI18 | EDA Revision Session | Sagar Chhabriya 
 
 
 
 
 
 
 
 
 
EDA Revision Session 
 
 
 
 
 
 
Agenda 
• Handling Missing Data 
• Detecting and Handling Outliers 
• Standardizing Inconsistent Text Data 
• Data Transformation Techniques 
• Normalisation and Standardization 
• Categorical Data Encoding 
• Data Aggregation 
• Creating and Interpreting Matplotlib Visualizations 
 
Link to Notebook
'''