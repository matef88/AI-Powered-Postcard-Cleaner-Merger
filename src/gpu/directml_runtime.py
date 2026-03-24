"""
DirectML GPU runtime for ONNX inference.

Provides GPU-accelerated inference using DirectML execution provider
for ONNX Runtime on Windows with DirectX 12 compatible GPUs.
"""

import gc
from pathlib import Path
from typing import Dict, List, Optional, Any
import numpy as np
from loguru import logger

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    ort = None


class DirectMLRuntime:
    """
    GPU runtime using DirectML for ONNX inference.

    Features:
    - GPU-accelerated inference on Windows
    - Automatic session management
    - Memory optimization
    - Fallback to CPU if GPU unavailable
    """

    def __init__(
        self,
        device_id: int = 0,
        auto_fallback: bool = True,
    ):
        """
        Initialize DirectML runtime.

        Args:
            device_id: GPU device ID to use
            auto_fallback: Fall back to CPU if DirectML unavailable
        """
        self.device_id = device_id
        self.auto_fallback = auto_fallback

        # Session cache
        self._sessions: Dict[str, ort.InferenceSession] = {}

        # Check availability
        self._directml_available = self._check_directml()
        self._provider = self._get_provider()

        if self._directml_available:
            logger.info(f"DirectML runtime initialized on GPU {device_id}")
        else:
            logger.warning("DirectML unavailable, using CPU fallback")

    def _check_directml(self) -> bool:
        """Check if DirectML is available."""
        if not ONNX_AVAILABLE:
            logger.error("ONNX Runtime not installed")
            return False

        available_providers = ort.get_available_providers()
        if 'DmlExecutionProvider' in available_providers:
            return True

        logger.warning("DmlExecutionProvider not available")
        return False

    def _get_provider(self) -> List[str]:
        """Get list of execution providers to try."""
        if self._directml_available:
            return [
                ('DmlExecutionProvider', {'device_id': self.device_id}),
                'CPUExecutionProvider',
            ]
        return ['CPUExecutionProvider']

    def create_session(
        self,
        model_path: str,
        session_options: Optional[dict] = None,
    ) -> ort.InferenceSession:
        """
        Create or retrieve a cached inference session.

        Args:
            model_path: Path to ONNX model file
            session_options: Optional session configuration

        Returns:
            ONNX InferenceSession
        """
        # Check cache
        if model_path in self._sessions:
            return self._sessions[model_path]

        if not ONNX_AVAILABLE:
            raise RuntimeError("ONNX Runtime not installed")

        # Create session options
        so = ort.SessionOptions()

        if session_options:
            # Apply custom options
            if 'graph_optimization_level' in session_options:
                so.graph_optimization_level = session_options['graph_optimization_level']
            if 'intra_op_num_threads' in session_options:
                so.intra_op_num_threads = session_options['intra_op_num_threads']
            if 'inter_op_num_threads' in session_options:
                so.inter_op_num_threads = session_options['inter_op_num_threads']

        # Enable memory pattern optimization
        so.enable_mem_pattern = True

        # Create session
        try:
            session = ort.InferenceSession(
                model_path,
                sess_options=so,
                providers=self._provider,
            )

            # Log session info
            provider_names = [p[0] if isinstance(p, tuple) else p for p in session.get_providers()]
            logger.debug(f"Session created for {model_path} with providers: {provider_names}")

            # Cache session
            self._sessions[model_path] = session

            return session

        except Exception as e:
            logger.error(f"Failed to create session for {model_path}: {e}")
            raise

    def run(
        self,
        session: ort.InferenceSession,
        inputs: Dict[str, np.ndarray],
    ) -> List[np.ndarray]:
        """
        Run inference on a session.

        Args:
            session: ONNX InferenceSession
            inputs: Input name to array mapping

        Returns:
            List of output arrays
        """
        try:
            outputs = session.run(None, inputs)
            return outputs

        except Exception as e:
            logger.error(f"Inference failed: {e}")
            raise

    def remove_session(self, model_path: str) -> None:
        """
        Remove and cleanup a session.

        Args:
            model_path: Path to model whose session should be removed
        """
        if model_path in self._sessions:
            session = self._sessions.pop(model_path)

            # Clean up session
            del session

            # Force garbage collection
            gc.collect()

            logger.debug(f"Removed session for {model_path}")

    def clear_all_sessions(self) -> None:
        """Clear all cached sessions."""
        model_paths = list(self._sessions.keys())

        for path in model_paths:
            self.remove_session(path)

        logger.info("Cleared all sessions")

    def get_session_info(self, session: ort.InferenceSession) -> Dict[str, Any]:
        """
        Get information about a session.

        Args:
            session: ONNX InferenceSession

        Returns:
            Dictionary with session information
        """
        inputs = session.get_inputs()
        outputs = session.get_outputs()

        return {
            "providers": session.get_providers(),
            "inputs": [
                {"name": i.name, "shape": i.shape, "type": i.type}
                for i in inputs
            ],
            "outputs": [
                {"name": o.name, "shape": o.shape, "type": o.type}
                for o in outputs
            ],
        }

    def is_gpu_available(self) -> bool:
        """Check if GPU acceleration is available."""
        return self._directml_available

    def get_device_info(self) -> Dict[str, Any]:
        """Get information about available devices."""
        info = {
            "directml_available": self._directml_available,
            "onnx_available": ONNX_AVAILABLE,
            "active_sessions": len(self._sessions),
        }

        if ONNX_AVAILABLE:
            info["available_providers"] = ort.get_available_providers()

        return info

    def __del__(self):
        """Cleanup on destruction."""
        try:
            self.clear_all_sessions()
        except Exception:
            pass
