
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

PDF_PATH = Path(__file__).parent / "data/feature_engineering.pdf"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def test_chunking():

    try:
        print("Loading PDF...")

        loader = PyPDFLoader(PDF_PATH)
        documents = loader.load()
        print(f"Total PDF pages: {len(documents)}")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            # length_function=len,
            # separators=["\n\n", "\n", " ", ""]
        )

        chunks = text_splitter.split_documents(documents)

        print("\n========== CHUNKING INFORMATION ==========")

        print(f"Total pages: {len(documents)}")
        print(f"Chunk size: {CHUNK_SIZE}")
        print(f"Chunk overlap: {CHUNK_OVERLAP}")
        print(f"Total chunks generated: {len(chunks)}")

        print("==========================================")

        print("\n========== SAMPLE CHUNKS ==========")

        for i, chunk in enumerate(chunks[:5]):
            print(f"\n--- CHUNK {i + 1} ---")
            print("Content:")
            print(chunk.page_content[:500])

            print("\nMetadata:")
            print(chunk.metadata)

            print("\nCharacter count:")
            print(len(chunk.page_content))

        print("\n===================================")

        if chunks:
            print("\nSUCCESS: Document chunking is working!")
            print(f"Original pages: {len(documents)}")
            print(f"Generated chunks: {len(chunks)}")

        else:
            print("\nFAILED: No chunks were generated.")

    except Exception as e:
        print(f"\nERROR: {e}")


if __name__ == "__main__":
    test_chunking()



# Response in Terminal
'''
/Volumes/Coding Work Place/ragbot/test_chunking.py:4: DeprecationWarning: `langchain-community` is being sunset and is no longer actively maintained. See https://github.com/langchain-ai/langchain-community/issues/674 for details and migration guidance toward standalone integration packages.
  from langchain_community.document_loaders import PyPDFLoader
Loading PDF...
Total PDF pages: 18

========== CHUNKING INFORMATION ==========
Total pages: 18
Chunk size: 1000
Chunk overlap: 200
Total chunks generated: 19
==========================================

========== SAMPLE CHUNKS ==========

--- CHUNK 1 ---
Content:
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

Metadata:
{'producer': 'Microsoft® Word for Microsoft 365', 'creator': 'Microsoft® Word for Microsoft 365', 'creationdate': '2026-07-04T06:30:43+05:00', 'author': 'Sagar Chhabriya', 'moddate': '2026-07-04T06:30:43+05:00', 'source': '/Volumes/Coding Work Place/ragbot/data/feature_engineering.pdf', 'total_pages': 18, 'page': 0, 'page_label': '1'}

Character count:
400

--- CHUNK 2 ---
Content:
AI18 | EDA Revision Session | Sagar Chhabriya 
 
 
Feature engineering is the process of creating, modifying, selecting, and preparing input 
variables (features) so that a machine learning model can learn patterns more effectively. 
A good way to think about it is: 
Raw data → Feature Engineering → Better Features → Better Model Performance 
Feature engineering is often one of the most impactful parts of building machine learning 
systems. 
Main Categories of Feature Engineering 
These four cat

Metadata:
{'producer': 'Microsoft® Word for Microsoft 365', 'creator': 'Microsoft® Word for Microsoft 365', 'creationdate': '2026-07-04T06:30:43+05:00', 'author': 'Sagar Chhabriya', 'moddate': '2026-07-04T06:30:43+05:00', 'source': '/Volumes/Coding Work Place/ragbot/data/feature_engineering.pdf', 'total_pages': 18, 'page': 1, 'page_label': '2'}

Character count:
943

--- CHUNK 3 ---
Content:
AI18 | EDA Revision Session | Sagar Chhabriya 
 
F1. Feature transformation converts an existing feature into a different format while 
keeping the same information. 
The goal is usually to make relationships easier for models to learn. 
Examples 
Original Feature: Income = $100,000 
Transformations: 
• Log(Income)  
• Square Root(Income)  
• Income²  
• Standardized Income  
• Normalized Income 
 
Another example:  
• Age = 35 
Transform into:  
• Age Category = Adult 
Common transformations 
•

Metadata:
{'producer': 'Microsoft® Word for Microsoft 365', 'creator': 'Microsoft® Word for Microsoft 365', 'creationdate': '2026-07-04T06:30:43+05:00', 'author': 'Sagar Chhabriya', 'moddate': '2026-07-04T06:30:43+05:00', 'source': '/Volumes/Coding Work Place/ragbot/data/feature_engineering.pdf', 'total_pages': 18, 'page': 2, 'page_label': '3'}

Character count:
617

--- CHUNK 4 ---
Content:
AI18 | EDA Revision Session | Sagar Chhabriya 
 
F2. Feature construction creates new features by combining existing ones or using 
domain knowledge. [Add More Information] 
This is sometimes called feature creation. 
Height Weight 
180 cm 80 kg 
 
Construct: BMI = Weight / Height² 
BMI did not exist originally. 
Another example 
Original:  
• Purchase Date 
• Delivery Date 
Construct: 
• Delivery Time = Delivery Date − Purchase Date 
Another example 
• Length 
• Width 
Construct: 
• Area = Leng

Metadata:
{'producer': 'Microsoft® Word for Microsoft 365', 'creator': 'Microsoft® Word for Microsoft 365', 'creationdate': '2026-07-04T06:30:43+05:00', 'author': 'Sagar Chhabriya', 'moddate': '2026-07-04T06:30:43+05:00', 'source': '/Volumes/Coding Work Place/ragbot/data/feature_engineering.pdf', 'total_pages': 18, 'page': 3, 'page_label': '4'}

Character count:
734

--- CHUNK 5 ---
Content:
AI18 | EDA Revision Session | Sagar Chhabriya 
 
F3. Feature selection chooses the most useful features while removing irrelevant or 
redundant ones.  
Unlike feature extraction, the original features remain unchanged. 
Suppose you have: Feature Selection 
• Age 
• Gender 
• Income 
• Zip Code 
• Customer ID 
• Random Noise 
Feature selection may keep: 
• Age 
• Income 
• Gender 
And remove: 
• Customer ID 
• Random Noise 
 
Benefits 
• Faster training  
• Less overfitting  
• Better interpretab

Metadata:
{'producer': 'Microsoft® Word for Microsoft 365', 'creator': 'Microsoft® Word for Microsoft 365', 'creationdate': '2026-07-04T06:30:43+05:00', 'author': 'Sagar Chhabriya', 'moddate': '2026-07-04T06:30:43+05:00', 'source': '/Volumes/Coding Work Place/ragbot/data/feature_engineering.pdf', 'total_pages': 18, 'page': 4, 'page_label': '5'}

Character count:
946

===================================

SUCCESS: Document chunking is working!
Original pages: 18
Generated chunks: 19
'''