"""
Database Models

SQLAlchemy-style models for database entities.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Dict, Any, List
import json


@dataclass
class SessionModel:
    """Database model for sessions."""
    id: str
    name: str = ""
    input_folder: str = ""
    output_folder: str = ""
    status: str = "created"
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    config_json: str = "{}"
    statistics_json: str = "{}"
    
    @property
    def config(self) -> Dict[str, Any]:
        """Get config as dictionary."""
        return json.loads(self.config_json)
    
    @config.setter
    def config(self, value: Dict[str, Any]) -> None:
        """Set config from dictionary."""
        self.config_json = json.dumps(value)
    
    @property
    def statistics(self) -> Dict[str, Any]:
        """Get statistics as dictionary."""
        return json.loads(self.statistics_json)
    
    @statistics.setter
    def statistics(self, value: Dict[str, Any]) -> None:
        """Set statistics from dictionary."""
        self.statistics_json = json.dumps(value)
    
    @classmethod
    def from_row(cls, row: Dict[str, Any]) -> "SessionModel":
        """Create from database row."""
        return cls(
            id=row["id"],
            name=row.get("name", ""),
            input_folder=row.get("input_folder", ""),
            output_folder=row.get("output_folder", ""),
            status=row.get("status", "created"),
            created_at=row.get("created_at"),
            updated_at=row.get("updated_at"),
            config_json=row.get("config_json", "{}"),
            statistics_json=row.get("statistics_json", "{}"),
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "input_folder": self.input_folder,
            "output_folder": self.output_folder,
            "status": self.status,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "config": self.config,
            "statistics": self.statistics,
        }


@dataclass
class PostcardModel:
    """Database model for postcards."""
    id: Optional[int] = None
    session_id: str = ""
    pair_id: int = 0
    front_path: Optional[str] = None
    back_path: Optional[str] = None
    output_path: Optional[str] = None
    inpainted_path: Optional[str] = None
    status: str = "pending"
    error: Optional[str] = None
    metadata_json: str = "{}"
    created_at: Optional[datetime] = None
    
    @property
    def metadata(self) -> Dict[str, Any]:
        """Get metadata as dictionary."""
        return json.loads(self.metadata_json)
    
    @metadata.setter
    def metadata(self, value: Dict[str, Any]) -> None:
        """Set metadata from dictionary."""
        self.metadata_json = json.dumps(value)
    
    @classmethod
    def from_row(cls, row: Dict[str, Any]) -> "PostcardModel":
        """Create from database row."""
        return cls(
            id=row.get("id"),
            session_id=row.get("session_id", ""),
            pair_id=row.get("pair_id", 0),
            front_path=row.get("front_path"),
            back_path=row.get("back_path"),
            output_path=row.get("output_path"),
            inpainted_path=row.get("inpainted_path"),
            status=row.get("status", "pending"),
            error=row.get("error"),
            metadata_json=row.get("metadata_json", "{}"),
            created_at=row.get("created_at"),
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "session_id": self.session_id,
            "pair_id": self.pair_id,
            "front_path": self.front_path,
            "back_path": self.back_path,
            "output_path": self.output_path,
            "inpainted_path": self.inpainted_path,
            "status": self.status,
            "error": self.error,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


@dataclass
class ProcessingLog:
    """Processing log entry."""
    id: Optional[int] = None
    session_id: str = ""
    level: str = "INFO"
    message: str = ""
    timestamp: Optional[datetime] = None
    details_json: str = "{}"
    
    @property
    def details(self) -> Dict[str, Any]:
        """Get details as dictionary."""
        return json.loads(self.details_json)
    
    @details.setter
    def details(self, value: Dict[str, Any]) -> None:
        """Set details from dictionary."""
        self.details_json = json.dumps(value)
    
    @classmethod
    def from_row(cls, row: Dict[str, Any]) -> "ProcessingLog":
        """Create from database row."""
        return cls(
            id=row.get("id"),
            session_id=row.get("session_id", ""),
            level=row.get("level", "INFO"),
            message=row.get("message", ""),
            timestamp=row.get("timestamp"),
            details_json=row.get("details_json", "{}"),
        )
