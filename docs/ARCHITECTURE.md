# Postcard Cleaner - Architecture Documentation

## 📐 System Overview

Postcard Cleaner is a **4-stage AI-powered image processing pipeline** designed to automatically detect, classify, and remove handwritten numbers from postcard images.

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           Postcard Cleaner Pipeline                         │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐ │
│  │ Stage 1 │───▶│ Stage 2 │───▶│ Stage 3 │───▶│ Stage 4 │───▶│ Review  │ │
│  │  OBB    │    │ Pairing │    │ Format  │    │ Segment │    │Inpaint  │ │
│  │ Detect  │    │         │    │         │    │         │    │         │ │
│  └─────────┘    └─────────┘    └─────────┘    └─────────┘    └─────────┘ │
│       │              │              │              │              │         │
│       ▼              ▼              ▼              ▼              ▼         │
│  Postcard        Front/Back     Merged        Number         Clean       │
│  Detection       Pairs         Composites    Masks           Output      │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 🏗️ Module Structure

```
src/
├── core/                    # Core pipeline and configuration
│   ├── config.py          # Configuration management
│   ├── exceptions.py      # Custom exceptions
│   ├── manager.py         # Processing mode manager
│   ├── pipeline.py        # Main pipeline orchestrator
│   ├── session.py         # Session state management
│   ├── alignment.py       # Image alignment
│   ├── texture.py         # Texture generation
│   └── merger.py          # Image merging
│
├── detection/              # Detection and segmentation
│   ├── detector.py        # Number segmentor (Stage 4)
│   ├── postcard_detector.py # Postcard detector (Stage 1)
│   ├── models.py          # Data models
│   └── preprocessor.py    # Image preprocessing
│
├── inpainting/             # Inpainting module
│   ├── inpainter.py       # Main inpainter
│   ├── mask_generator.py  # Mask generation
│   ├── opencv_fallback.py # OpenCV fallback
│   └── background_analyzer.py # Complexity analysis
│
├── pairing/                # Postcard pairing (Stage 2)
│   ├── matcher.py         # Matching algorithm
│   ├── scorer.py          # Pair scoring
│   └── models.py          # Pairing models
│
├── formatting/             # Image formatting (Stage 3)
│   ├── extractor.py       # Postcard extraction
│   ├── merger.py          # Image merging
│   └── margins.py         # Margin application
│
├── gpu/                    # GPU acceleration
│   ├── directml_runtime.py # DirectML runtime
│   ├── memory_manager.py  # Memory management
│   └── batch_processor.py # Batch processing
│
├── ocr/                    # OCR module (optional)
│   ├── recognizer.py      # Text recognition
│   └── number_filter.py   # Number filtering
│
├── gui/                    # PyQt6 GUI
│   ├── app.py             # Main application
│   ├── main_window_v2.py  # Main window
│   ├── widgets/           # UI widgets
│   ├── dialogs/           # Dialogs
│   └── workers/           # Background workers
│
├── utils/                  # Utility functions
│   ├── image_utils.py     # Image I/O and manipulation
│   ├── geometry.py        # Geometry utilities
│   └── logging_utils.py   # Logging configuration
│
└── database/               # Database (optional)
    ├── connection.py      # Database connection
    └── models.py          # ORM models
```

## 🔄 Processing Pipeline

### Stage 1: Postcard Detection (YOLOv8-OBB)

**Purpose**: Detect postcards in scanner images with oriented bounding boxes.

**Input**: Raw scanner images (BGR, HWC format)

**Output**: 
- Oriented bounding boxes with angle information
- Front/back classification for each postcard

**Model**: YOLOv8-OBB (ONNX format)

```python
from src.detection.postcard_detector import PostcardDetector

detector = PostcardDetector(config, gpu_runtime)
result = detector.detect(image)
# result.boxes -> List[BoundingBox] with OBB points and angles
```

### Stage 2: Intelligent Pairing

**Purpose**: Match front-back pairs using scoring algorithm.

**Input**: Stage 1 detection results

**Output**:
- Matched postcard pairs
- Orphan postcards (unmatched)

**Algorithm**: Hungarian-style matching with weighted scoring

```python
from src.pairing.matcher import PostcardMatcher

matcher = PostcardMatcher()
pairing_result = matcher.match(detections)
# pairing_result.pairs -> List[PostcardPair]
# pairing_result.orphans -> List[Orphan]
```

### Stage 3: Presentation Formatting

**Purpose**: Extract, deskew, merge, and apply margins.

**Input**: Paired postcards from Stage 2

**Output**: Formatted composite images

**Operations**:
1. Extract postcards using OBB perspective transform
2. Deskew rotated images
3. Merge front-back pairs
4. Apply decorative margins

```python
from src.formatting.extractor import PostcardExtractor
from src.formatting.merger import PostcardMerger
from src.formatting.margins import MarginApplicator

extractor = PostcardExtractor()
front_extracted = extractor.extract_from_obb(front_image, front_bbox)
```

### Stage 4: Number Segmentation

**Purpose**: Detect and classify numbers (pencil/pen/printed).

**Input**: Formatted composite images

**Output**:
- Bounding boxes for each number
- Pixel-level masks for inpainting
- Classification (pencil, pen, printed)

**Model**: YOLOv8-seg (ONNX format)

```python
from src.detection.detector import NumberSegmentor

segmentor = NumberSegmentor(config, gpu_runtime)
result = segmentor.segment(image)
# result.boxes -> List[BoundingBox]
# result.masks -> List[np.ndarray]
# result.combined_mask -> np.ndarray
```

### Final: Inpainting

**Purpose**: Remove pencil numbers while preserving image quality.

**Input**: 
- Original image
- Binary mask

**Output**: Cleaned image

**Methods**:
- **LaMa**: Deep learning-based inpainting (high quality)
- **OpenCV**: Fast traditional inpainting (Telea/Navier-Stokes)
- **Adaptive**: Automatic selection based on background complexity

```python
from src.inpainting.inpainter import Inpainter

inpainter = Inpainter(config, gpu_runtime)
cleaned = inpainter.inpaint(image, mask)
```

## 🎛️ Processing Modes

The application supports multiple processing modes:

### Mode A: Merge
```
Front + Back → Texture Composite
```
Pure merge without AI processing.

### Mode B: Expand
```
Single Image → Texture Margin
```
Add decorative margins to single images.

### Mode C: Clean
```
Back Image → AI Clean → Cleaned Back
```
Remove numbers from back images only.

### Mode D: Full Pipeline
```
Front + Back → Align → Clean Back → Merge
```
Complete pipeline with all stages.

## 🔧 Configuration System

Configuration is managed hierarchically:

1. **Base config**: `config/config.yaml`
2. **Local overrides**: `config/config.local.yaml` (git-ignored)
3. **Environment variables**: `POSTCARD_CLEANER_*`

```python
from src.core.config import Config

config = Config("config/config.yaml")

# Access values with dot notation
model_path = config.get("detection.model_path")
confidence = config.get("detection.confidence_threshold", 0.5)

# Set values
config.set("processing.mode", "auto")
```

## 🖥️ GPU Acceleration

The application uses DirectML for GPU acceleration on Windows:

```python
from src.gpu.directml_runtime import DirectMLRuntime

runtime = DirectMLRuntime(device_id=0)

# Check availability
if runtime.is_gpu_available():
    session = runtime.create_session("model.onnx")
    outputs = runtime.run(session, {"input": input_tensor})
```

### Memory Management

```python
from src.gpu.memory_manager import GPUMemoryManager

manager = GPUMemoryManager()

# Check memory pressure
if manager.check_memory_pressure():
    manager.cleanup()

# Optimize batch size
batch_size = manager.optimize_batch_size(
    requested_batch_size=8,
    image_size=(1024, 1024),
    channels=3
)
```

## 📊 Data Models

### BoundingBox
```python
@dataclass
class BoundingBox:
    x: int
    y: int
    width: int
    height: int
    confidence: float
    class_id: int
    class_name: str
    obb_points: Optional[np.ndarray]  # For OBB
    angle: Optional[float]
```

### DetectionResult
```python
@dataclass
class DetectionResult:
    boxes: List[BoundingBox]
    image_shape: Tuple[int, ...]
    inference_time_ms: float
```

### SegmentationResult
```python
@dataclass
class SegmentationResult:
    boxes: List[BoundingBox]
    masks: List[np.ndarray]
    combined_mask: Optional[np.ndarray]
    image_shape: Tuple[int, ...]
    inference_time_ms: float
```

## 🔌 Extension Points

### Custom Inpainting Methods

```python
from src.inpainting.inpainter import Inpainter

class CustomInpainter(Inpainter):
    def _inpaint_custom(self, image, mask):
        # Custom implementation
        return result
```

### Custom Pairing Scorers

```python
from src.pairing.scorer import PairScorer, ScoringWeights

weights = ScoringWeights(
    size_weight=0.5,
    aspect_ratio_weight=0.3,
    proximity_weight=0.1,
    exclusivity_weight=0.1
)
scorer = PairScorer(weights=weights)
```

### Custom Margin Templates

```python
from src.formatting.margins import MarginTemplate, MarginStyle

template = MarginTemplate(
    name="Custom",
    style=MarginStyle.SIMPLE_WHITE,
    top=100,
    bottom=100,
    left=100,
    right=100
)
```

## 🚀 Performance Considerations

### Memory Optimization

1. **Streaming Processing**: Stage 3 & 4 are combined in streaming mode to reduce memory usage
2. **Batch Processing**: Configurable batch sizes with automatic memory management
3. **Lazy Loading**: Models are loaded on-demand and can be unloaded

### GPU Utilization

1. **Session Caching**: ONNX sessions are cached to avoid repeated initialization
2. **Batch Inference**: Multiple images processed in single GPU call
3. **Memory Pooling**: GPU memory is pooled and reused

### Recommended Settings

| Image Size | Batch Size | GPU Memory |
|------------|------------|------------|
| 1024x1024  | 8          | 4GB        |
| 2048x2048  | 4          | 6GB        |
| 4096x4096  | 2          | 8GB+       |

## 🐛 Error Handling

The application uses a custom exception hierarchy:

```python
from src.core.exceptions import (
    PostcardCleanerError,    # Base exception
    ConfigurationError,       # Config issues
    ModelLoadError,          # Model loading failures
    ProcessingError,         # Processing failures
    GPUError,                # GPU-related errors
    DetectionError,          # Detection failures
    InpaintingError,         # Inpainting failures
)
```

All exceptions include context about what failed and why.
