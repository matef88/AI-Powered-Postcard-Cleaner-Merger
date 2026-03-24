"""
Postcard Cleaner - AI-Powered Postcard Image Processing

A comprehensive toolkit for automatically detecting, removing 
handwritten numbers from postcard images using deep learning.

Features:
- 4-stage processing pipeline
- YOLOv8-OOB postcard detection
- Intelligent front/back pairing
- Presentation formatting & merging
- Number segmentation with pencil/pen/printed classification
- AI-powered inpainting (LaMa/OpenCV fallback)

- PyQt6 GUI application
- GPU acceleration via DirectML

Modules:
    core: Pipeline orchestation, configuration, exceptions
    core: Session management, texture processing
    database: Connection models
    detection: Postcard detector, number segmentor, preprocessor
    formatting: Extractor, merger, margins
    gpu: DirectML runtime, batch processor, memory manager
    gui: Main window, widgets, dialogs
    inpainting: Inpainter, mask generator, background analyzer
    ocr: OCR recognizer, number filter
    pairing: Matcher, scorer, models
    utils: Image utilities, geometry utilities, logging utilities
"""

__version__ = "1.0.0"
__author__ = "Postcard Cleaner Team"
