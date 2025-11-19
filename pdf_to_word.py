#!/usr/bin/env python3
"""
PDF to Word Converter using DeepSeek OCR
Converts scanned PDF files to Word documents using DeepSeek's OCR API
"""

import os
import base64
import argparse
from pathlib import Path
from typing import List, Optional
from io import BytesIO

from openai import OpenAI
from pdf2image import convert_from_path
from docx import Document
from docx.shared import Inches, Pt
from PIL import Image
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class DeepSeekOCR:
    """DeepSeek OCR client for text recognition"""

    def __init__(self, api_key: Optional[str] = None):
        """Initialize DeepSeek OCR client"""
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        if not self.api_key:
            raise ValueError("DeepSeek API key is required. Set DEEPSEEK_API_KEY environment variable.")

        self.client = OpenAI(
            api_key=self.api_key,
            base_url="https://api.deepseek.com"
        )

    def image_to_base64(self, image: Image.Image) -> str:
        """Convert PIL Image to base64 string"""
        buffered = BytesIO()
        image.save(buffered, format="PNG")
        return base64.b64encode(buffered.getvalue()).decode('utf-8')

    def recognize_text(self, image: Image.Image) -> str:
        """Recognize text from an image using DeepSeek OCR"""
        # Convert image to base64
        base64_image = self.image_to_base64(image)

        # Call DeepSeek API with vision model
        response = self.client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{base64_image}"
                            }
                        },
                        {
                            "type": "text",
                            "text": "Please extract all text from this image. Preserve the layout and formatting as much as possible. Return only the extracted text without any additional comments."
                        }
                    ]
                }
            ],
            temperature=0.0
        )

        return response.choices[0].message.content.strip()


class PDFToWordConverter:
    """Convert scanned PDF files to Word documents using OCR"""

    def __init__(self, api_key: Optional[str] = None):
        """Initialize the converter"""
        self.ocr = DeepSeekOCR(api_key)

    def pdf_to_images(self, pdf_path: str, dpi: int = 300) -> List[Image.Image]:
        """Convert PDF pages to images"""
        print(f"Converting PDF to images (DPI: {dpi})...")
        images = convert_from_path(pdf_path, dpi=dpi)
        print(f"Converted {len(images)} page(s)")
        return images

    def images_to_text(self, images: List[Image.Image]) -> List[str]:
        """Convert images to text using OCR"""
        texts = []
        total = len(images)

        for i, image in enumerate(images, 1):
            print(f"Processing page {i}/{total}...")
            text = self.ocr.recognize_text(image)
            texts.append(text)

        return texts

    def create_word_document(self, texts: List[str], output_path: str):
        """Create a Word document from extracted texts"""
        print(f"Creating Word document: {output_path}")

        doc = Document()

        # Add title
        title = doc.add_heading('OCR Extracted Document', 0)

        # Add each page's text
        for i, text in enumerate(texts, 1):
            # Add page heading
            doc.add_heading(f'Page {i}', level=1)

            # Add text content
            paragraph = doc.add_paragraph(text)
            paragraph.style.font.size = Pt(11)

            # Add page break except for the last page
            if i < len(texts):
                doc.add_page_break()

        # Save document
        doc.save(output_path)
        print(f"Word document saved successfully!")

    def convert(self, pdf_path: str, output_path: Optional[str] = None, dpi: int = 300):
        """Convert PDF to Word document"""
        # Validate input
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        # Set output path
        if output_path is None:
            output_path = pdf_path.with_suffix('.docx')
        else:
            output_path = Path(output_path)

        print(f"Converting: {pdf_path}")
        print(f"Output: {output_path}")
        print("-" * 50)

        # Step 1: Convert PDF to images
        images = self.pdf_to_images(str(pdf_path), dpi=dpi)

        # Step 2: Extract text using OCR
        texts = self.images_to_text(images)

        # Step 3: Create Word document
        self.create_word_document(texts, str(output_path))

        print("-" * 50)
        print(f"Conversion completed successfully!")
        print(f"Output file: {output_path}")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Convert scanned PDF files to Word documents using DeepSeek OCR"
    )
    parser.add_argument(
        "pdf_file",
        help="Path to the input PDF file"
    )
    parser.add_argument(
        "-o", "--output",
        help="Path to the output Word document (default: same name as PDF with .docx extension)"
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="DPI for PDF to image conversion (default: 300)"
    )
    parser.add_argument(
        "--api-key",
        help="DeepSeek API key (overrides DEEPSEEK_API_KEY environment variable)"
    )

    args = parser.parse_args()

    try:
        converter = PDFToWordConverter(api_key=args.api_key)
        converter.convert(args.pdf_file, args.output, args.dpi)
    except Exception as e:
        print(f"Error: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
