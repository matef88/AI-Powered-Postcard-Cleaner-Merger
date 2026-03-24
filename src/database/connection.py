"""
Database Connection

SQLite database connection management.
"""

import sqlite3
from pathlib import Path
from typing import Optional, List, Dict, Any
from contextlib import contextmanager
from loguru import logger

from src.core.config import Config
from src.core.exceptions import DatabaseError


class DatabaseConnection:
    """
    SQLite database connection manager.
    
    Provides connection pooling and transaction support.
    """
    
    def __init__(self, config: Config):
        """
        Initialize database connection.
        
        Args:
            config: Application configuration
        """
        self.config = config
        
        # Database path
        db_path = config.get("database.path", "data/postcard_cleaner.db")
        self.db_path = Path(db_path)
        
        # Ensure directory exists
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Connection
        self._connection: Optional[sqlite3.Connection] = None
        
        # Initialize database
        self._initialize()

    def _initialize(self) -> None:
        """Initialize database schema."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # Sessions table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    name TEXT,
                    input_folder TEXT,
                    output_folder TEXT,
                    status TEXT DEFAULT 'created',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    config_json TEXT,
                    statistics_json TEXT
                )
            """)
            
            # Postcards table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS postcards (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    pair_id INTEGER,
                    front_path TEXT,
                    back_path TEXT,
                    output_path TEXT,
                    inpainted_path TEXT,
                    status TEXT DEFAULT 'pending',
                    error TEXT,
                    metadata_json TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (session_id) REFERENCES sessions(id)
                )
            """)
            
            # Create indexes
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_postcards_session
                ON postcards(session_id)
            """)
            
            conn.commit()
            logger.debug("Database schema initialized")

    @contextmanager
    def get_connection(self):
        """
        Get database connection context manager.
        
        Yields:
            sqlite3.Connection
        """
        conn = sqlite3.connect(
            str(self.db_path),
            detect_types=sqlite3.PARSE_DECLTYPES,
        )
        conn.row_factory = sqlite3.Row
        
        try:
            yield conn
        except Exception as e:
            conn.rollback()
            raise DatabaseError(f"Database error: {e}")
        finally:
            conn.close()

    def execute(
        self,
        query: str,
        params: tuple = (),
    ) -> sqlite3.Cursor:
        """
        Execute a query.
        
        Args:
            query: SQL query
            params: Query parameters
            
        Returns:
            Cursor with results
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            conn.commit()
            return cursor

    def fetch_one(
        self,
        query: str,
        params: tuple = (),
    ) -> Optional[Dict[str, Any]]:
        """
        Fetch a single row.
        
        Args:
            query: SQL query
            params: Query parameters
            
        Returns:
            Row as dictionary or None
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            row = cursor.fetchone()
            
            if row:
                return dict(row)
            return None

    def fetch_all(
        self,
        query: str,
        params: tuple = (),
    ) -> List[Dict[str, Any]]:
        """
        Fetch all rows.
        
        Args:
            query: SQL query
            params: Query parameters
            
        Returns:
            List of row dictionaries
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()
            
            return [dict(row) for row in rows]

    def insert(
        self,
        table: str,
        data: Dict[str, Any],
    ) -> int:
        """
        Insert a row.
        
        Args:
            table: Table name
            data: Column values
            
        Returns:
            Last row ID
        """
        columns = ", ".join(data.keys())
        placeholders = ", ".join("?" * len(data))
        
        query = f"INSERT INTO {table} ({columns}) VALUES ({placeholders})"
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, tuple(data.values()))
            conn.commit()
            return cursor.lastrowid

    def update(
        self,
        table: str,
        data: Dict[str, Any],
        where: str,
        where_params: tuple = (),
    ) -> int:
        """
        Update rows.
        
        Args:
            table: Table name
            data: Column values to update
            where: WHERE clause
            where_params: WHERE parameters
            
        Returns:
            Number of rows affected
        """
        set_clause = ", ".join(f"{k} = ?" for k in data.keys())
        query = f"UPDATE {table} SET {set_clause} WHERE {where}"
        
        params = tuple(data.values()) + where_params
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            conn.commit()
            return cursor.rowcount

    def delete(
        self,
        table: str,
        where: str,
        params: tuple = (),
    ) -> int:
        """
        Delete rows.
        
        Args:
            table: Table name
            where: WHERE clause
            params: WHERE parameters
            
        Returns:
            Number of rows deleted
        """
        query = f"DELETE FROM {table} WHERE {where}"
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            conn.commit()
            return cursor.rowcount

    def __repr__(self) -> str:
        """String representation."""
        return f"DatabaseConnection(path={self.db_path})"
