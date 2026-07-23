"""THis purpose of is for dual purpose for the both the conversion of the files into markdown

for less token usage and better understanding 


and also tool for any request for converting the books to markdown


"""


import os
import logging
from markitdown import MarkItDown
from src.config.config import setup_logging,config
from langchain.tools import tool


# Logger
setup_logging()

logger=logging.getLogger(__name__)


# Markdown converter
txt_converter=MarkItDown()


# Uploaded file converted to markdown

def convert_markdown_to_text(file_path: str):

    # FIle Validation
    if not os.path.exists(file_path):
        logger.error(f"File not found: '{file_path}'")
        return {"valid": False, "reason": "File not found."}

    # Size validation

    if os.path.getsize(file_path) < config.MAX_FILE_LIMIT:
            logger.info(f"File size inside the {config.MAX_FILE_LIMIT} limit")


    if os.path.getsize(file_path) > config.MAX_FILE_LIMIT:
        logger.warning(f"File size Extends the {config.MAX_FILE_LIMIT}")

    # Conversion of the markdown
    try:
        result = txt_converter.convert(file_path)
        markdown_text = result.text_content

        if not markdown_text or not markdown_text.strip():
            logger.warning(f"No content extracted from file: '{file_path}'")
            return f"No extractable content found in '{file_path}'."

        logger.info(f"Conversion successful, {len(markdown_text)} chars produced")
        return markdown_text
    

    except FileNotFoundError:
        logger.error(f"File not found: '{file_path}'")
        return f"Error: file '{file_path}' not found."

    
    except Exception as e:
        logger.error(f"MarkItDown conversion failed: {e}")
        return f"Error converting file to markdown: {e}"



if __name__=="__main__":

    path = os.path.join("src", "tools", "Foundations-of-Machine-Learning-Mehryar-Mohri-Afshin-Rostamizadeh-Ameet-Talwalkar.pdf")

    resp = convert_markdown_to_text(path)    

    print(len(resp))