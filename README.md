# PDF to Word Converter using DeepSeek-OCR

A Python tool to convert scanned PDF files into editable Word documents using the official [DeepSeek-OCR](https://github.com/deepseek-ai/DeepSeek-OCR) model.

## Features

- Convert scanned PDFs to Word documents with high accuracy
- Uses the official DeepSeek-OCR model from Hugging Face
- Supports multiple resolution modes (512, 640, 1024, 1280)
- GPU acceleration with CUDA support (CPU fallback available)
- Markdown-formatted output for better document structure
- Simple command-line interface

## Prerequisites

- Python 3.8+
- CUDA 11.8+ (recommended for GPU acceleration, optional)
- PyTorch 2.6.0+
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

### 1. Clone this repository:
```bash
git clone <repository-url>
cd ocr
```

### 2. Install PyTorch with CUDA support (for GPU):
```bash
# For CUDA 11.8
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu121

# For CPU only
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
```

### 3. Install other dependencies:
```bash
pip install transformers pdf2image python-docx Pillow accelerate

# Install Flash Attention for better performance (GPU only)
pip install flash-attn==2.7.3 --no-build-isolation
```

Or install all at once:
```bash
pip install -r requirements.txt
```

**Note:** Flash Attention installation requires a CUDA-compatible GPU and may take several minutes.

## Usage

### Basic Usage

Convert a PDF file to Word document:
```bash
python pdf_to_word.py document.pdf
```

This will create `document.docx` in the same directory.

### Advanced Options

**Specify output file:**
```bash
python pdf_to_word.py input.pdf -o output.docx
```

**High quality conversion (higher resolution):**
```bash
python pdf_to_word.py document.pdf --base-size 1280 --dpi 400
```

**Use CPU instead of GPU:**
```bash
python pdf_to_word.py document.pdf --device cpu
```

**Use different model:**
```bash
python pdf_to_word.py document.pdf --model deepseek-ai/DeepSeek-OCR
```

## Command Line Options

```
positional arguments:
  pdf_file              Path to the input PDF file

optional arguments:
  -h, --help            Show this help message and exit
  -o OUTPUT, --output OUTPUT
                        Path to the output Word document
  --dpi DPI             DPI for PDF to image conversion (default: 300)
  --base-size {512,640,1024,1280}
                        Base resolution for OCR processing (default: 1024)
  --device {cuda,cpu}   Device to run model on (default: cuda if available)
  --model MODEL         DeepSeek-OCR model name (default: deepseek-ai/DeepSeek-OCR)
```

## Resolution Modes

The `--base-size` parameter controls the OCR processing resolution:

- **512** - Tiny (512×512) - Fastest, lower accuracy
- **640** - Small (640×640) - Good balance
- **1024** - Base (1024×1024) - Default, recommended
- **1280** - Large (1280×1280) - Highest accuracy, slower

Higher resolutions provide better OCR accuracy but require more memory and processing time.

## How It Works

1. **PDF to Images**: Converts each PDF page to a high-resolution image using `pdf2image`
2. **OCR Processing**: Uses DeepSeek-OCR model with transformers to extract text in markdown format
3. **Word Generation**: Creates a formatted Word document with extracted text using `python-docx`

## Example Usage in Python

```python
from pdf_to_word import PDFToWordConverter

# Initialize converter (GPU)
converter = PDFToWordConverter(device="cuda")

# Convert PDF to Word with custom settings
converter.convert(
    pdf_path="scanned_document.pdf",
    output_path="output.docx",
    dpi=300,
    base_size=1024
)
```

## Project Structure

```
ocr/
├── pdf_to_word.py      # Main conversion script
├── requirements.txt    # Python dependencies
├── .gitignore          # Git ignore rules
└── README.md          # This file
```

## Performance Notes

- **First Run**: The model (~10-15GB) will be downloaded from Hugging Face on first use
- **GPU Memory**: Requires ~16GB GPU memory for base resolution (1024)
- **Processing Time**: ~5-10 seconds per page on GPU, longer on CPU
- **CPU Mode**: Slower but works without GPU (recommended for small documents only)

## Troubleshooting

**Error: "CUDA out of memory"**
- Use a smaller `--base-size` (e.g., 640 or 512)
- Use `--device cpu` to run on CPU
- Process fewer pages at a time

**Error: "poppler not found"**
- Install poppler-utils (see Prerequisites section)

**Slow performance:**
- Ensure you're using GPU with `--device cuda`
- Install Flash Attention for better performance
- Use lower resolution `--base-size` if quality is acceptable

**Model download fails:**
- Check your internet connection
- Ensure you have ~20GB free disk space
- Try using a HuggingFace mirror if needed

## System Requirements

### Minimum (CPU mode):
- Python 3.8+
- 16GB RAM
- 20GB free disk space

### Recommended (GPU mode):
- Python 3.8+
- NVIDIA GPU with 16GB+ VRAM
- 32GB RAM
- 30GB free disk space
- CUDA 11.8+

## References

- [DeepSeek-OCR GitHub Repository](https://github.com/deepseek-ai/DeepSeek-OCR)
- [DeepSeek-OCR Model on Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-OCR)
- Paper: Wei, Haoran, et al. "DeepSeek-OCR: Contexts Optical Compression." arXiv preprint arXiv:2510.18234 (2025)

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
