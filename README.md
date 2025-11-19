# PDF to Word Converter using DeepSeek OCR

A simple Python tool to convert scanned PDF files into editable Word documents using DeepSeek's OCR API.

## Features

- Convert scanned PDFs to Word documents
- Uses DeepSeek's vision model for accurate text recognition
- Preserves document structure with page-by-page conversion
- Configurable DPI for image quality
- Simple command-line interface

## Prerequisites

- Python 3.7+
- DeepSeek API key ([Get one here](https://platform.deepseek.com/))
- poppler-utils (for PDF to image conversion)

### Installing poppler-utils

**Ubuntu/Debian:**
```bash
sudo apt-get install poppler-utils
```

**macOS:**
```bash
brew install poppler
```

**Windows:**
Download from [poppler for Windows](https://github.com/oschwartz10612/poppler-windows/releases/)

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd ocr
```

2. Install Python dependencies:
```bash
pip install -r requirements.txt
```

3. Set up your DeepSeek API key:
```bash
cp .env.example .env
# Edit .env and add your DEEPSEEK_API_KEY
```

## Usage

### Basic Usage

Convert a PDF file to Word document:
```bash
python pdf_to_word.py input.pdf
```

This will create `input.docx` in the same directory.

### Specify Output File

```bash
python pdf_to_word.py input.pdf -o output.docx
```

### Adjust Image Quality

Use higher DPI for better quality (slower processing):
```bash
python pdf_to_word.py input.pdf --dpi 400
```

### Provide API Key via Command Line

```bash
python pdf_to_word.py input.pdf --api-key your_api_key_here
```

## Command Line Options

```
usage: pdf_to_word.py [-h] [-o OUTPUT] [--dpi DPI] [--api-key API_KEY] pdf_file

positional arguments:
  pdf_file              Path to the input PDF file

optional arguments:
  -h, --help            Show this help message and exit
  -o OUTPUT, --output OUTPUT
                        Path to the output Word document
  --dpi DPI             DPI for PDF to image conversion (default: 300)
  --api-key API_KEY     DeepSeek API key (overrides environment variable)
```

## How It Works

1. **PDF to Images**: Converts each PDF page to a high-resolution image using `pdf2image`
2. **OCR Processing**: Sends each image to DeepSeek's vision model for text extraction
3. **Word Generation**: Creates a formatted Word document with extracted text using `python-docx`

## Example

```python
from pdf_to_word import PDFToWordConverter

# Initialize converter
converter = PDFToWordConverter(api_key="your_api_key")

# Convert PDF to Word
converter.convert("scanned_document.pdf", "output.docx", dpi=300)
```

## Project Structure

```
ocr/
├── pdf_to_word.py      # Main conversion script
├── requirements.txt    # Python dependencies
├── .env.example        # Example environment variables
└── README.md          # This file
```

## Limitations

- Processing time depends on the number of pages and API response time
- OCR accuracy depends on image quality and text clarity
- API costs apply based on DeepSeek's pricing

## Troubleshooting

**Error: "DeepSeek API key is required"**
- Make sure you've set the `DEEPSEEK_API_KEY` in your `.env` file or pass it via `--api-key`

**Error: "PDF file not found"**
- Check that the PDF file path is correct

**Error: "poppler not found"**
- Install poppler-utils (see Prerequisites section)

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
