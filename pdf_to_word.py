#!/usr/bin/env python3
"""
PDF to Word Converter using DeepSeek OCR
Converts scanned PDF files to Word documents using the official DeepSeek-OCR model
Repository: https://github.com/deepseek-ai/DeepSeek-OCR
"""

import argparse
import tempfile
from pathlib import Path
from typing import List, Optional

import torch
from transformers import AutoModel, AutoTokenizer
from pdf2image import convert_from_path
from docx import Document
from docx.shared import Pt
from PIL import Image


class DeepSeekOCR:
    """DeepSeek OCR client using the official DeepSeek-OCR model"""

    def __init__(self, model_name: str = "deepseek-ai/DeepSeek-OCR", device: str = "cuda"):
        """
        Initialize DeepSeek OCR model

        Args:
            model_name: HuggingFace model identifier
            device: Device to run model on ('cuda' or 'cpu')
        """
        print(f"Loading DeepSeek-OCR model: {model_name}")
        print("This may take a few minutes on first run...")

        self.device = device

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )

        # Load model
        self.model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32
        )

        # Move model to device and set to eval mode
        self.model = self.model.to(device).eval()

        print(f"Model loaded successfully on {device}")

    def recognize_text(self, image: Image.Image, base_size: int = 1024, output_format: str = "markdown") -> str:
        """
        Recognize text from an image using DeepSeek OCR

        Args:
            image: PIL Image to process
            base_size: Base resolution for processing (512, 640, 1024, or 1280)
            output_format: Output format ('markdown' or 'text')

        Returns:
            Extracted text from the image
        """
        # Save image to temporary file
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp_file:
            image.save(tmp_file.name, 'JPEG')
            tmp_path = tmp_file.name

        try:
            # Construct prompt based on desired output format
            if output_format == "markdown":
                prompt = "<image>\n<|grounding|>Convert the document to markdown."
            else:
                prompt = "<image>\nFree OCR."

            # Run inference using the official method
            with torch.no_grad():
                result = self.model.infer(
                    self.tokenizer,
                    prompt=prompt,
                    image_file=tmp_path,
                    base_size=base_size
                )

            return result.strip()

        finally:
            # Clean up temporary file
            Path(tmp_path).unlink(missing_ok=True)


class PDFToWordConverter:
    """Convert scanned PDF files to Word documents using OCR"""

    def __init__(self, model_name: str = "deepseek-ai/DeepSeek-OCR", device: str = "cuda"):
        """
        Initialize the converter

        Args:
            model_name: DeepSeek-OCR model name
            device: Device to run inference on ('cuda' or 'cpu')
        """
        self.ocr = DeepSeekOCR(model_name=model_name, device=device)

    def pdf_to_images(self, pdf_path: str, dpi: int = 300) -> List[Image.Image]:
        """Convert PDF pages to images"""
        print(f"\nConverting PDF to images (DPI: {dpi})...")
        images = convert_from_path(pdf_path, dpi=dpi)
        print(f"Converted {len(images)} page(s)")
        return images

    def images_to_text(self, images: List[Image.Image], base_size: int = 1024) -> List[str]:
        """
        Convert images to text using OCR

        Args:
            images: List of PIL Images
            base_size: Resolution for OCR processing

        Returns:
            List of extracted text for each page
        """
        texts = []
        total = len(images)

        for i, image in enumerate(images, 1):
            print(f"\nProcessing page {i}/{total}...")
            text = self.ocr.recognize_text(image, base_size=base_size)
            texts.append(text)
            print(f"Extracted {len(text)} characters")

        return texts

    def create_word_document(self, texts: List[str], output_path: str):
        """Create a Word document from extracted texts"""
        print(f"\nCreating Word document: {output_path}")

        doc = Document()

        # Add title
        doc.add_heading('OCR Extracted Document', 0)

        # Add each page's text
        for i, text in enumerate(texts, 1):
            # Add page heading
            doc.add_heading(f'Page {i}', level=1)

            # Add text content (handle markdown formatting)
            # For simplicity, we'll add as plain text
            # You could use a markdown parser here for better formatting
            paragraph = doc.add_paragraph(text)
            paragraph.style.font.size = Pt(11)

            # Add page break except for the last page
            if i < len(texts):
                doc.add_page_break()

        # Save document
        doc.save(output_path)
        print(f"Word document saved successfully!")

    def convert(
        self,
        pdf_path: str,
        output_path: Optional[str] = None,
        dpi: int = 300,
        base_size: int = 1024
    ):
        """
        Convert PDF to Word document

        Args:
            pdf_path: Path to input PDF file
            output_path: Path to output Word document (optional)
            dpi: DPI for PDF to image conversion
            base_size: Resolution for OCR (512, 640, 1024, or 1280)
        """
        # Validate input
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        # Set output path
        if output_path is None:
            output_path = pdf_path.with_suffix('.docx')
        else:
            output_path = Path(output_path)

        print("=" * 60)
        print(f"PDF to Word Conversion using DeepSeek-OCR")
        print("=" * 60)
        print(f"Input PDF: {pdf_path}")
        print(f"Output Word: {output_path}")
        print(f"DPI: {dpi}")
        print(f"OCR Resolution: {base_size}x{base_size}")

        # Step 1: Convert PDF to images
        images = self.pdf_to_images(str(pdf_path), dpi=dpi)

        # Step 2: Extract text using OCR
        texts = self.images_to_text(images, base_size=base_size)

        # Step 3: Create Word document
        self.create_word_document(texts, str(output_path))

        print("\n" + "=" * 60)
        print(f"Conversion completed successfully!")
        print(f"Output file: {output_path}")
        print("=" * 60)


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Convert scanned PDF files to Word documents using DeepSeek OCR",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python pdf_to_word.py document.pdf

  # Specify output file
  python pdf_to_word.py document.pdf -o output.docx

  # High quality conversion
  python pdf_to_word.py document.pdf --dpi 400 --base-size 1280

  # Use CPU instead of GPU
  python pdf_to_word.py document.pdf --device cpu

Resolution options (base-size):
  512  - Tiny (512x512)
  640  - Small (640x640)
  1024 - Base (1024x1024) [default]
  1280 - Large (1280x1280)
        """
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
        "--base-size",
        type=int,
        default=1024,
        choices=[512, 640, 1024, 1280],
        help="Base resolution for OCR processing (default: 1024)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cuda", "cpu"],
        help="Device to run model on (default: cuda if available)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="deepseek-ai/DeepSeek-OCR",
        help="DeepSeek-OCR model name (default: deepseek-ai/DeepSeek-OCR)"
    )

    args = parser.parse_args()

    try:
        # Check CUDA availability
        if args.device == "cuda" and not torch.cuda.is_available():
            print("Warning: CUDA not available, falling back to CPU")
            args.device = "cpu"

        converter = PDFToWordConverter(model_name=args.model, device=args.device)
        converter.convert(
            args.pdf_file,
            args.output,
            dpi=args.dpi,
            base_size=args.base_size
        )
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
