<div align="center">

# 🖼️ Postcard Cleaner

**AI-Powered Postcard Image Processing Pipeline**

*Automatically detect, classify, and remove handwritten numbers from postcard images*

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-lightgrey)](https://github.com)
[![GPU](https://img.shields.io/badge/GPU-DirectML%20%7C%20CUDA-orange)](https://github.com)
[![Code Style](https://img.shields.io/badge/Code%20Style-Black-purple)](https://github.com/psf/black)

<img src="docs\2026-03-24_23-07-19.png" alt="Postcard Cleaner Application Screenshot" width="80%">

</div>

---

## ✨ Features

<table>
<tr>
<td width="50%">

### 🔍 **Smart Detection**
- **YOLOv8-OBB** for oriented postcard detection
- **Instance Segmentation** for precise number masking
- **Automatic Classification** (pencil/pen/printed)

</td>
<td width="50%">

### 🎨 **Intelligent Inpainting**
- **LaMa Integration** for AI-powered restoration
- **OpenCV Fallback** for fast processing
- **Adaptive Method Selection** based on background complexity

</td>
</tr>
<tr>
<td width="50%">

### 🔄 **4-Stage Pipeline**
1. Postcard Detection (OBB)
2. Front/Back Pairing
3. Presentation Formatting
4. Number Segmentation

</td>
<td width="50%">

### 🖥️ **Modern GUI**
- **PyQt6** Desktop Application
- **Real-time Preview** with before/after comparison
- **Batch Processing** with progress tracking

</td>
</tr>
</table>

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.10+** (3.11 recommended)
- **Windows 10/11** with DirectX 12 GPU (or Linux with CUDA)
- **8GB+ RAM** (16GB recommended for large batches)

### Installation

```bash
# Clone the repository
git clone https://github.com/matef88/AI-Powered-Postcard-Cleaner-Merger.git
cd AI-Powered-Postcard-Cleaner-Merger

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux

# Install dependencies
pip install -r requirements.txt

# Download models (first run)
python -m src.main --download-models
```

### Launch GUI

```bash
python -m src.main
```

### Command Line Usage

```bash
# Batch process a folder
python -m src.main --no-gui --input ./scans --output ./cleaned

# With custom config
python -m src.main --config config/config.local.yaml

# Debug mode
python -m src.main --debug
```

---

## 📖 Usage Examples

### Python API

```python
from src.core.config import Config
from src.core.pipeline import Pipeline

# Load configuration
config = Config("config/config.yaml")

# Initialize pipeline
pipeline = Pipeline(config)

# Process scanner images
result = pipeline.process_scanner_images(
    image_paths=["scan001.jpg", "scan002.jpg"],
    output_folder="output/"
)

# Check results
print(f"Detected: {result.total_postcards_detected} postcards")
print(f"Created: {result.total_pairs} pairs")
print(f"Numbers found: {result.total_numbers_detected}")

# Access processed postcards
for postcard in result.postcards:
    if postcard.cleaned_image is not None:
        # Save or use the cleaned image
        pass
```

### Processing Modes

```python
from src.core.manager import PipelineManager, ProcessingMode, JobItem
from src.core.texture import MarginConfig, MarginType

manager = PipelineManager()

# Mode A: Merge front + back
job = JobItem(id="001", paths=["front.jpg", "back.jpg"], is_pair=True)
manager.process_job(job, ProcessingMode.MERGE, margin_config, output_dir)

# Mode B: Expand single image with margins
job = JobItem(id="002", paths=["image.jpg"], is_pair=False)
manager.process_job(job, ProcessingMode.EXPAND, margin_config, output_dir)

# Mode C: Clean numbers from back only
job = JobItem(id="003", paths=["back.jpg"], is_pair=False)
manager.process_job(job, ProcessingMode.CLEAN, margin_config, output_dir)

# Mode D: Full pipeline (align → clean → merge)
job = JobItem(id="004", paths=["front.jpg", "back.jpg"], is_pair=True)
manager.process_job(job, ProcessingMode.FULL, margin_config, output_dir)
```

### Inpainting Only

```python
from src.inpainting.inpainter import Inpainter
from src.detection.detector import NumberSegmentor

# Detect numbers
segmentor = NumberSegmentor(config, gpu_runtime)
result = segmentor.segment(image)

# Get pencil masks
pencil_mask = result.get_combined_pencil_mask()

# Inpaint
inpainter = Inpainter(config, gpu_runtime)
cleaned = inpainter.inpaint(image, pencil_mask)
```

---

## 📁 Project Structure

```
postcard-cleaner/
├── 📂 src/                    # Source code
│   ├── 📂 core/              # Core pipeline & config
│   │   ├── pipeline.py       # Main orchestrator
│   │   ├── manager.py        # Processing modes
│   │   └── config.py         # Configuration
│   ├── 📂 detection/         # Detection models
│   │   ├── detector.py       # Number segmentor
│   │   └── postcard_detector.py
│   ├── 📂 inpainting/        # Inpainting module
│   │   ├── inpainter.py      # Main inpainter
│   │   └── mask_generator.py
│   ├── 📂 gui/               # PyQt6 GUI
│   │   ├── app.py
│   │   └── widgets/
│   └── 📂 utils/             # Utilities
├── 📂 config/                # Configuration files
│   └── config.yaml           # Main config
├── 📂 models/                # ONNX models (downloaded)
├── 📂 docs/                  # Documentation
│   ├── ARCHITECTURE.md       # System design
│   └── API_REFERENCE.md      # API docs
├── 📄 requirements.txt       # Dependencies
├── 📄 pyproject.toml         # Project config
└── 📄 README.md              # This file
```

---

## ⚙️ Configuration

### Main Configuration (`config/config.yaml`)

```yaml
# Detection settings
detection:
  model_path: "models/number_segmentor.onnx"
  confidence_threshold: 0.5
  input_size: 1024

# Inpainting settings
inpainting:
  method: "adaptive"  # "lama", "opencv", or "adaptive"
  mask_dilation: 10

# Processing settings
processing:
  mode: "review"  # "review" or "auto"
  batch_size: 4
```

### Local Overrides

Create `config/config.local.yaml` for local settings (git-ignored):

```yaml
gpu:
  device_id: 0

processing:
  batch_size: 8
```

### Environment Variables

```bash
# Override config via environment
export POSTCARD_CLEANER_GPU_DEVICE_ID=0
export POSTCARD_CLEANER_PROCESSING_BATCH_SIZE=8
```

---

## 🎯 Performance

| Image Size | Batch Size | GPU Memory | Time/Image |
|------------|------------|------------|------------|
| 1024×1024  | 8          | 4GB        | ~150ms     |
| 2048×2048  | 4          | 6GB        | ~300ms     |
| 4096×4096  | 2          | 8GB+       | ~600ms     |

*Benchmarks on RTX 3060 with DirectML*

---

## 🛠️ Development

### Setup Development Environment

```bash
# Install dev dependencies
pip install -r requirements.txt -r requirements-dev.txt

# Run tests
pytest tests/

# Format code
black src/
isort src/

# Type checking
mypy src/
```

### Run Linting

```bash
flake8 src/ --max-line-length=88
```

---

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for details.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- [YOLOv8](https://github.com/ultralytics/ultralytics) - Object detection
- [LaMa](https://github.com/advimman/lama) - Image inpainting
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) - Model inference
- [OpenCV](https://opencv.org/) - Image processing
- [PyQt6](https://www.riverbankcomputing.com/software/pyqt/) - GUI framework

---

<div align="center">

**[⬆ Back to Top](#-postcard-cleaner)**

Made with ❤️ by the Postcard Cleaner Team

</div>
