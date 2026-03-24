# Postcard Cleaner - API Reference

## Core Modules

### Configuration

#### `src.core.config.Config`

Configuration manager with hierarchical settings.

```python
from src.core.config import Config

# Initialize
config = Config("config/config.yaml")

# Get values (with dot notation)
model_path = config.get("detection.model_path")
confidence = config.get("detection.confidence_threshold", default=0.5)

# Set values
config.set("processing.mode", "auto")

# Get entire section
detection_config = config.get_section("detection")

# Validate
config.validate()

# Reload from files
config.reload()
```

**Methods:**

| Method | Description |
|--------|-------------|
| `get(key, default)` | Get configuration value |
| `set(key, value)` | Set configuration value |
| `get_section(section)` | Get entire section as dict |
| `to_dict()` | Return full configuration |
| `validate()` | Validate required keys |
| `reload()` | Reload from files |

---

### Pipeline

#### `src.core.pipeline.Pipeline`

Main processing pipeline orchestrator.

```python
from src.core.pipeline import Pipeline, PipelineStage, PipelineResult

# Initialize
pipeline = Pipeline(config)

# Process scanner images
result = pipeline.process_scanner_images(
    image_paths=["scan1.jpg", "scan2.jpg"],
    output_folder="output/"
)

# Check results
print(f"Detected: {result.total_postcards_detected} postcards")
print(f"Created: {result.total_pairs} pairs")
print(f"Stage: {result.stage}")

# Process single image
detection = pipeline.detect_single("scan.jpg")

# Set callbacks
pipeline.set_progress_callback(on_progress)
pipeline.set_stage_callback(on_stage_change)
```

**Pipeline Stages:**

| Stage | Description |
|-------|-------------|
| `IDLE` | Not processing |
| `DETECTING_POSTCARDS` | Stage 1: YOLOv8-OBB detection |
| `PAIRING` | Stage 2: Front-back matching |
| `FORMATTING` | Stage 3: Extraction and merging |
| `SEGMENTING_NUMBERS` | Stage 4: Number segmentation |
| `REVIEWING` | Awaiting user review |
| `INPAINTING` | Removing numbers |
| `COMPLETED` | Processing complete |
| `FAILED` | Processing failed |

**PipelineResult Fields:**

| Field | Type | Description |
|-------|------|-------------|
| `postcards` | List[ProcessedPostcard] | Processed postcards |
| `total_scanner_images` | int | Number of input images |
| `total_postcards_detected` | int | Detected postcards |
| `total_pairs` | int | Matched pairs |
| `total_orphans` | int | Unmatched postcards |
| `total_numbers_detected` | int | All numbers found |
| `pencil_numbers` | int | Pencil classifications |
| `stage` | PipelineStage | Current stage |
| `error_message` | str | Error if failed |

---

### Pipeline Manager

#### `src.core.manager.PipelineManager`

Processing mode manager for V2 hybrid workflow.

```python
from src.core.manager import PipelineManager, ProcessingMode, JobItem
from src.core.texture import MarginConfig, MarginType

# Initialize
manager = PipelineManager(legacy_pipeline=pipeline)

# Create job
job = JobItem(
    id="pair_001",
    paths=["front.jpg", "back.jpg"],
    is_pair=True
)

# Configure margin
margin = MarginConfig(
    type=MarginType.FIXED_PIXEL,
    value=50
)

# Process job
success = manager.process_job(
    job=job,
    mode=ProcessingMode.FULL,
    margin_config=margin,
    output_dir=Path("output/"),
    resize_max=1600
)
```

**Processing Modes:**

| Mode | Description |
|------|-------------|
| `MERGE` | Front + Back → Texture composite |
| `EXPAND` | Single image → Texture margin |
| `CLEAN` | Back only → AI cleaned |
| `FULL` | Complete pipeline |

---

## Detection Modules

### Postcard Detector

#### `src.detection.postcard_detector.PostcardDetector`

Stage 1: Detect postcards with oriented bounding boxes.

```python
from src.detection.postcard_detector import PostcardDetector

detector = PostcardDetector(config, gpu_runtime)

# Detect in single image
result = detector.detect(image)

# Get detections by type
fronts = result.get_fronts()
backs = result.get_backs()

# Convert to pairing format
postcards = detector.detect_to_postcards(image, source_path="scan.jpg")
```

**DetectionResult Fields:**

| Field | Type | Description |
|-------|------|-------------|
| `boxes` | List[BoundingBox] | Detected bounding boxes |
| `image_shape` | Tuple | (H, W, C) |
| `inference_time_ms` | float | Inference time |

---

### Number Segmentor

#### `src.detection.detector.NumberSegmentor`

Stage 4: Detect and segment numbers.

```python
from src.detection.detector import NumberSegmentor

segmentor = NumberSegmentor(config, gpu_runtime)

# Detect bounding boxes only
result = segmentor.detect(image)

# Segment with masks
result = segmentor.segment(image)

# Get inpainting mask
mask, boxes = segmentor.get_inpainting_mask(image, dilation=5)

# Batch processing
results = segmentor.detect_batch(images)
```

**SegmentationResult Fields:**

| Field | Type | Description |
|-------|------|-------------|
| `boxes` | List[BoundingBox] | Detected numbers |
| `masks` | List[np.ndarray] | Pixel masks |
| `combined_mask` | np.ndarray | Combined mask |
| `image_shape` | Tuple | Image dimensions |
| `inference_time_ms` | float | Inference time |

---

### Bounding Box Model

#### `src.detection.models.BoundingBox`

```python
from src.detection.models import BoundingBox

# Create from corner format
box = BoundingBox.from_xyxy(10, 20, 110, 120)

# Create from OBB points
box = BoundingBox.from_obb(points_4x2, confidence=0.95)

# Properties
print(box.bbox)      # (x, y, w, h)
print(box.center)    # (cx, cy)
print(box.area)      # pixels
print(box.aspect_ratio)
```

---

## Inpainting Modules

### Inpainter

#### `src.inpainting.inpainter.Inpainter`

Remove numbers from images.

```python
from src.inpainting.inpainter import Inpainter

inpainter = Inpainter(config, gpu_runtime)

# Basic inpainting
cleaned = inpainter.inpaint(image, mask)

# Force specific method
cleaned = inpainter.inpaint(image, mask, force_method="lama")
cleaned = inpainter.inpaint(image, mask, force_method="opencv")

# Generate mask from regions
mask = inpainter.generate_mask(
    image_shape=(height, width),
    regions=[(x, y, w, h), ...]
)

# Check if LaMa is loaded
if inpainter.is_loaded():
    inpainter.unload()
```

**Methods:**

| Method | Description |
|--------|-------------|
| `inpaint(image, mask, force_method)` | Inpaint masked regions |
| `generate_mask(shape, regions)` | Create binary mask |
| `is_loaded()` | Check LaMa availability |
| `unload()` | Free GPU memory |

---

### Mask Generator

#### `src.inpainting.mask_generator.MaskGenerator`

```python
from src.inpainting.mask_generator import MaskGenerator

generator = MaskGenerator(dilation=5, blur=3)

# From bounding boxes
mask = generator.generate(image_shape, regions)

# From polygons
mask = generator.generate_from_polygons(image_shape, polygons)

# Refine mask
refined = generator.refine_mask(mask, image, use_edge_detection=True)

# Combine masks
combined = generator.combine_masks([mask1, mask2], operation="union")
```

---

### Background Analyzer

#### `src.inpainting.background_analyzer.BackgroundAnalyzer`

```python
from src.inpainting.background_analyzer import BackgroundAnalyzer

analyzer = BackgroundAnalyzer()

# Analyze complexity (0.0 = simple, 1.0 = complex)
complexity = analyzer.analyze(image, mask)

# Get dominant background color
color = analyzer.get_dominant_color(image, mask)

# Check if uniform
is_uniform = analyzer.is_uniform_background(image, mask, threshold=0.1)
```

---

## GPU Modules

### DirectML Runtime

#### `src.gpu.directml_runtime.DirectMLRuntime`

```python
from src.gpu.directml_runtime import DirectMLRuntime

runtime = DirectMLRuntime(device_id=0)

# Check availability
if runtime.is_gpu_available():
    # Create session
    session = runtime.create_session("model.onnx")
    
    # Run inference
    outputs = runtime.run(session, {"input_name": input_tensor})
    
    # Get session info
    info = runtime.get_session_info(session)
    
    # Cleanup
    runtime.remove_session("model.onnx")
    runtime.clear_all_sessions()
```

---

### Memory Manager

#### `src.gpu.memory_manager.GPUMemoryManager`

```python
from src.gpu.memory_manager import GPUMemoryManager, get_memory_manager

manager = get_memory_manager()

# Get memory stats
stats = manager.get_memory_usage()
print(f"Memory: {stats['total_memory_mb']:.1f} MB")

# Check pressure
if manager.check_memory_pressure():
    manager.cleanup()

# Optimize batch size
batch_size = manager.optimize_batch_size(
    requested_batch_size=8,
    image_size=(1024, 1024),
    channels=3
)

# Aggressive cleanup
manager.aggressive_cleanup()
```

---

### Batch Processor

#### `src.gpu.batch_processor.BatchProcessor`

```python
from src.gpu.batch_processor import BatchProcessor

processor = BatchProcessor(
    default_batch_size=4,
    max_batch_size=16,
    memory_aware=True
)

# Process with callback
results = processor.process_batch(
    items=images,
    process_fn=process_function,
    progress_callback=lambda done, total: print(f"{done}/{total}")
)

# Generator mode
for batch_result in processor.process_batch_generator(items, process_fn):
    handle_result(batch_result)
```

---

## Utility Modules

### Image Utilities

#### `src.utils.image_utils`

```python
from src.utils.image_utils import (
    load_image,
    save_image,
    resize_image,
    pad_image,
    create_thumbnail,
    blend_images,
    draw_bounding_box,
)

# Load image (handles Unicode paths on Windows)
image = load_image("path/to/image.jpg", color_mode="bgr")

# Save image (handles Unicode paths)
save_image(image, "output.jpg", quality=95)

# Resize with options
resized = resize_image(image, max_size=1024)
resized = resize_image(image, target_size=(800, 600), keep_aspect=True)

# Pad to size
padded = pad_image(image, target_size=(1024, 1024), color=(255, 255, 255))

# Create thumbnail
thumb = create_thumbnail(image, size=150)

# Blend images
blended = blend_images(image1, image2, alpha=0.5)

# Draw bounding box
annotated = draw_bounding_box(image, (x, y, w, h), color=(0, 255, 0), label="Number")
```

---

### Geometry Utilities

#### `src.utils.geometry`

```python
from src.utils.geometry import (
    calculate_iou,
    calculate_overlap,
    point_in_bbox,
    clamp_bbox,
    expand_bbox,
    bbox_to_xyxy,
    xyxy_to_bbox,
    calculate_bbox_center,
    calculate_bbox_area,
    merge_bboxes,
    calculate_distance,
)

# IoU calculation
iou = calculate_iou(box1, box2)

# Check point in box
inside = point_in_bbox((x, y), bbox)

# Clamp to image bounds
clamped = clamp_bbox(bbox, image_size=(width, height))

# Expand by pixels
expanded = expand_bbox(bbox, pixels=10, image_size=(w, h))

# Convert formats
xyxy = bbox_to_xyxy(bbox)
bbox = xyxy_to_bbox(xyxy)

# Calculate properties
center = calculate_bbox_center(bbox)
area = calculate_bbox_area(bbox)

# Merge multiple boxes
merged = merge_bboxes([box1, box2, box3])

# Distance between boxes
dist = calculate_distance(box1, box2)
```

---

### Logging Utilities

#### `src.utils.logging_utils`

```python
from src.utils.logging_utils import setup_logging, get_logger

# Setup logging
setup_logging(
    level="INFO",
    log_dir="data/logs",
    log_file="app.log"
)

# Get logger
logger = get_logger("my_module")
logger.info("Message")
```

---

## Exceptions

```python
from src.core.exceptions import (
    PostcardCleanerError,   # Base exception
    ConfigurationError,     # Config issues
    ModelLoadError,         # Model loading failed
    ProcessingError,        # Processing failed
    GPUError,               # GPU errors
    OutOfMemoryError,       # GPU OOM
    DetectionError,         # Detection failed
    OCRError,               # OCR failed
    InpaintingError,        # Inpainting failed
    ValidationError,        # Validation failed
)

try:
    result = pipeline.process_scanner_images(paths, output)
except ModelLoadError as e:
    print(f"Model {e.model_name} failed: {e.reason}")
except DetectionError as e:
    print(f"Detection failed at {e.image_path}: {e.reason}")
```
