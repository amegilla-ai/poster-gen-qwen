"""
Simple caching for LLM responses and generated images
"""

import json
import hashlib
import logging
from pathlib import Path
from typing import Optional, Any

logger = logging.getLogger(__name__)


class SimpleCache:
    """Simple file-based cache for LLM responses and images"""
    
    def __init__(self, cache_dir: Path):
        """
        Initialize cache
        
        Args:
            cache_dir: Directory to store cache files
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.llm_cache_dir = self.cache_dir / "llm"
        self.image_cache_dir = self.cache_dir / "images"
        self.llm_cache_dir.mkdir(exist_ok=True)
        self.image_cache_dir.mkdir(exist_ok=True)
    
    def _hash_key(self, key: str) -> str:
        """Generate hash for cache key"""
        return hashlib.sha256(key.encode()).hexdigest()
    
    def get_llm_response(self, prompt: str, model: str = "default") -> Optional[str]:
        """
        Get cached LLM response
        
        Args:
            prompt: The prompt text
            model: Model identifier
            
        Returns:
            Cached response or None if not found
        """
        cache_key = f"{model}:{prompt}"
        cache_hash = self._hash_key(cache_key)
        cache_file = self.llm_cache_dir / f"{cache_hash}.json"
        
        if cache_file.exists():
            try:
                with open(cache_file, 'r') as f:
                    data = json.load(f)
                    logger.debug(f"Cache hit for LLM prompt (hash: {cache_hash[:8]}...)")
                    return data.get("response")
            except Exception as e:
                logger.warning(f"Error reading cache: {e}")
        
        return None
    
    def set_llm_response(self, prompt: str, response: str, model: str = "default") -> None:
        """
        Cache LLM response
        
        Args:
            prompt: The prompt text
            response: The LLM response
            model: Model identifier
        """
        cache_key = f"{model}:{prompt}"
        cache_hash = self._hash_key(cache_key)
        cache_file = self.llm_cache_dir / f"{cache_hash}.json"
        
        try:
            with open(cache_file, 'w') as f:
                json.dump({
                    "prompt": prompt[:200],  # Store truncated prompt for reference
                    "model": model,
                    "response": response
                }, f)
            logger.debug(f"Cached LLM response (hash: {cache_hash[:8]}...)")
        except Exception as e:
            logger.warning(f"Error writing cache: {e}")
    
    def get_image(self, prompt: str, width: int, height: int) -> Optional[bytes]:
        """
        Get cached generated image
        
        Args:
            prompt: Image generation prompt
            width: Image width
            height: Image height
            
        Returns:
            Cached image bytes or None if not found
        """
        cache_key = f"{prompt}:{width}x{height}"
        cache_hash = self._hash_key(cache_key)
        cache_file = self.image_cache_dir / f"{cache_hash}.jpg"
        
        if cache_file.exists():
            try:
                with open(cache_file, 'rb') as f:
                    logger.debug(f"Cache hit for image (hash: {cache_hash[:8]}...)")
                    return f.read()
            except Exception as e:
                logger.warning(f"Error reading image cache: {e}")
        
        return None
    
    def set_image(self, prompt: str, width: int, height: int, image_bytes: bytes) -> None:
        """
        Cache generated image
        
        Args:
            prompt: Image generation prompt
            width: Image width
            height: Image height
            image_bytes: Image data
        """
        cache_key = f"{prompt}:{width}x{height}"
        cache_hash = self._hash_key(cache_key)
        cache_file = self.image_cache_dir / f"{cache_hash}.jpg"
        
        try:
            with open(cache_file, 'wb') as f:
                f.write(image_bytes)
            logger.debug(f"Cached image (hash: {cache_hash[:8]}...)")
        except Exception as e:
            logger.warning(f"Error writing image cache: {e}")
    
    def clear(self) -> None:
        """Clear all cache files"""
        import shutil
        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir)
            self.cache_dir.mkdir(parents=True)
            self.llm_cache_dir.mkdir(exist_ok=True)
            self.image_cache_dir.mkdir(exist_ok=True)
            logger.info("Cache cleared")


# Global cache instance
_cache_instance = None

def get_cache() -> SimpleCache:
    """Get or create global cache instance"""
    global _cache_instance
    if _cache_instance is None:
        from utilities.config import PROJECT_ROOT
        cache_dir = PROJECT_ROOT / ".cache"
        _cache_instance = SimpleCache(cache_dir)
    return _cache_instance
