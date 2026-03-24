# Contributing to Postcard Cleaner

First off, thank you for considering contributing to Postcard Cleaner! 🎉

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [How to Contribute](#how-to-contribute)
- [Pull Request Process](#pull-request-process)
- [Coding Standards](#coding-standards)
- [Commit Messages](#commit-messages)

## Code of Conduct

This project and everyone participating in it is governed by basic principles of respect and professionalism. By participating, you are expected to uphold this code. Please report unacceptable behavior to the project maintainers.

## Getting Started

- Make sure you have a [GitHub account](https://github.com)
- Fork the repository on GitHub
- Read the [ARCHITECTURE.md](docs/ARCHITECTURE.md) to understand the codebase
- Check existing [Issues](https://github.com/matef88/AI-Powered-Postcard-Cleaner-Merger/issues) for tasks

## Development Setup

### Prerequisites

- Python 3.10 or higher
- Git
- A DirectX 12 compatible GPU (Windows) or CUDA GPU (Linux)

### Setup Steps

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/AI-Powered-Postcard-Cleaner-Merger.git
cd AI-Powered-Postcard-Cleaner-Merger

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install development dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt

# Install pre-commit hooks
pre-commit install

# Run tests to verify setup
pytest tests/
```

### IDE Setup

We recommend using VS Code with the following extensions:
- Python
- Pylance
- Black Formatter
- isort

## How to Contribute

### Reporting Bugs

Before creating bug reports, please check existing issues. When creating a bug report, include:

1. **Clear title** - Summarize the bug
2. **Steps to reproduce** - Detailed steps
3. **Expected behavior** - What should happen
4. **Actual behavior** - What actually happened
5. **Environment** - OS, Python version, GPU
6. **Screenshots** - If applicable
7. **Logs** - Relevant log output

### Suggesting Features

Feature suggestions are welcome! Please include:

1. **Clear title** - Describe the feature
2. **Use case** - Why is this feature needed?
3. **Proposed solution** - How should it work?
4. **Alternatives** - Other solutions considered

### Code Contributions

1. **Pick an issue** - Comment that you're working on it
2. **Create a branch** - `feature/your-feature-name` or `fix/your-fix-name`
3. **Make changes** - Follow coding standards
4. **Add tests** - Ensure code coverage
5. **Update docs** - Update relevant documentation
6. **Submit PR** - Follow PR process below

## Pull Request Process

1. **Update documentation** for any new features
2. **Add tests** for new functionality
3. **Ensure all tests pass**: `pytest tests/`
4. **Run linting**: `flake8 src/`
5. **Format code**: `black src/ && isort src/`
6. **Update CHANGELOG.md** with your changes
7. **Request review** from maintainers

### PR Checklist

- [ ] Code follows project style guidelines
- [ ] All tests pass
- [ ] New tests added for new functionality
- [ ] Documentation updated
- [ ] CHANGELOG.md updated
- [ ] No new warnings introduced

## Coding Standards

### Python Style

We follow PEP 8 with some modifications:

- **Line length**: 88 characters (Black default)
- **Imports**: Use isort with Black profile
- **Type hints**: Required for public functions
- **Docstrings**: Google style for public APIs

### Code Formatting

```bash
# Format code
black src/

# Sort imports
isort src/

# Check linting
flake8 src/
```

### Type Hints

```python
# Good
def process_image(image: np.ndarray, threshold: float = 0.5) -> DetectionResult:
    """Process an image and return detection results."""
    pass

# Bad
def process_image(image, threshold=0.5):
    pass
```

### Docstrings

```python
def calculate_iou(box1: BoundingBox, box2: BoundingBox) -> float:
    """
    Calculate Intersection over Union (IoU) for two bounding boxes.

    Args:
        box1: First bounding box
        box2: Second bounding box

    Returns:
        IoU score between 0.0 and 1.0

    Raises:
        ValueError: If boxes have invalid dimensions

    Example:
        >>> iou = calculate_iou(box1, box2)
        >>> print(f"IoU: {iou:.2f}")
    """
    pass
```

### Error Handling

```python
# Use custom exceptions
from src.core.exceptions import ProcessingError, DetectionError

# Good
try:
    result = detector.detect(image)
except DetectionError as e:
    logger.error(f"Detection failed: {e}")
    raise ProcessingError(image_path, "detection", str(e))

# Bad
try:
    result = detector.detect(image)
except Exception as e:
    print(f"Error: {e}")
```

## Commit Messages

Follow these guidelines for commit messages:

### Format

```
<type>(<scope>): <subject>

<body>

<footer>
```

### Types

- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation only
- `style`: Formatting (no code change)
- `refactor`: Code refactoring
- `test`: Adding tests
- `chore`: Maintenance tasks

### Examples

```
feat(detection): add batch processing support

- Add process_batch() method to NumberSegmentor
- Implement dynamic batch sizing based on GPU memory
- Add progress callback for batch operations

Closes #123
```

```
fix(inpainting): handle empty mask edge case

Return original image when mask is empty instead of raising error.

Fixes #456
```

## Questions?

Feel free to open an issue with the "question" label or reach out to the maintainers.

Thank you for contributing! 🙏
