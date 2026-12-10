
from pathlib import Path
from pdf2image import convert_from_path
import pytesseract

def load_pdf(path):

    images = convert_from_path(path)

    print(f"Number of pages: {len(images)}")

    full_text = ""

    for page_number, image in enumerate(images, start=1):

        print(f"Processing page {page_number}...")

        text = pytesseract.image_to_string(image)

        full_text += text + "\n"

    with open("images.txt", "w", encoding="utf-8") as file:
        file.write(full_text)

    print("Text extracted successfully!")

    return full_text
