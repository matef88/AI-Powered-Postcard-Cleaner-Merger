# Changelog

All notable changes to Postcard Cleaner will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2024-01-15

### Added
- Initial release of Postcard Cleaner
- 4-stage processing pipeline
  - Stage 1: Postcard detection with YOLOv8-OBB
  - Stage 2: Intelligent front/back pairing
  - Stage 3: Presentation formatting and merging
  - Stage 4: Number segmentation with classification
- AI-powered inpainting with LaMa model
- OpenCV fallback for simple backgrounds
- Adaptive inpainting method selection
- PyQt6 desktop GUI application
- GPU acceleration via DirectML (Windows) and CUDA (Linux)
- Batch processing with progress tracking
- Multiple processing modes:
  - Merge: Front + Back → Composite
  - Expand: Single image with margins
  - Clean: AI number removal only
  - Full: Complete pipeline
- Configuration system with YAML files
- Session state management
- Comprehensive logging with loguru

### Detection Features
- Oriented bounding box (OBB) detection
- Front/back classification
- Number classification (pencil/pen/printed)
- Instance segmentation with pixel masks

### GUI Features
- Real-time preview
- Before/after comparison
- Batch job queue management
- Margin style selection
- Progress tracking
- Settings dialog

### Technical
- ONNX Runtime integration
- Memory-aware batch processing
- Lazy model loading
- Session caching for GPU models

## [0.9.0] - 2024-01-01

### Added
- Beta release for testing
- Core pipeline implementation
- Basic GUI functionality
- Model inference framework

### Known Issues
- Memory usage can be high for large batches
- Some edge cases in pairing algorithm

## [0.8.0] - 2023-12-15

### Added
- Alpha release
- Initial detection models
- Basic inpainting support
- Command-line interface

---

## Version History

| Version | Date | Description |
|---------|------|-------------|
| 1.0.0 | 2024-01-15 | Initial stable release |
| 0.9.0 | 2024-01-01 | Beta release |
| 0.8.0 | 2023-12-15 | Alpha release |

---

## Upcoming Features

### [1.1.0] - Planned
- OCR integration for number recognition
- Automatic number sequence detection
- Batch export with metadata
- Custom margin templates
- Plugin system for custom processors

### [1.2.0] - Planned
- macOS support
- Cloud processing option
- Collaborative review workflow
- Advanced filtering options

---

## Migration Guide

### Upgrading from 0.9.0 to 1.0.0

1. **Configuration changes**:
   - `detection.confidence` renamed to `detection.confidence_threshold`
   - New `inpainting.method` option: "adaptive"

2. **Model updates**:
   - Download new models using `--download-models`
   - Old models are compatible but deprecated

3. **API changes**:
   - `Pipeline.process()` renamed to `Pipeline.process_scanner_images()`
   - `DetectionResult.detections` renamed to `DetectionResult.boxes`

---

[1.0.0]: https://github.com/matef88/AI-Powered-Postcard-Cleaner-Merger/releases/tag/v1.0.0
[0.9.0]: https://github.com/matef88/AI-Powered-Postcard-Cleaner-Merger/releases/tag/v0.9.0
[0.8.0]: https://github.com/matef88/AI-Powered-Postcard-Cleaner-Merger/releases/tag/v0.8.0
