import re
import string

def clean_text(text: str) -> str:
    text = str(text).lower()
    
    # Remove URLs
    text = re.sub(r"http\S+", "", text)
    
    # Remove special characters
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    
    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()
    
    return text
