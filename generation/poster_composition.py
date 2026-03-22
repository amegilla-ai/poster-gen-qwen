"""
Poster Composer - Combine background image and text layer
"""

from io import BytesIO
from PIL import Image


class PosterComposer:
    """Compose final poster from background and text layers"""
    
    def compose(self, background_bytes, text_layer_bytes, output_format='PNG', quality=95):
        """
        Compose background and text layer into final poster
        
        Args:
            background_bytes: Background image (JPEG/PNG bytes)
            text_layer_bytes: Text layer with transparency (PNG bytes)
            output_format: Output format ('JPEG' or 'PNG')
            quality: JPEG quality (1-100)
            
        Returns:
            bytes: Composed image bytes
        """
        # Load images
        background = Image.open(BytesIO(background_bytes)).convert('RGBA')
        text_layer = Image.open(BytesIO(text_layer_bytes)).convert('RGBA')
        
        # Ensure same size
        if background.size != text_layer.size:
            print(f"  ⚠️  Resizing text layer from {text_layer.size} to {background.size}")
            text_layer = text_layer.resize(background.size, Image.LANCZOS)
        
        # Composite layers
        composed = Image.alpha_composite(background, text_layer)
        
        # Convert to output format
        if output_format == 'JPEG':
            # Convert to RGB (JPEG doesn't support transparency)
            final = composed.convert('RGB')
        else:
            final = composed
        
        # Save to bytes
        buffer = BytesIO()
        final.save(buffer, format=output_format, quality=quality)
        
        return buffer.getvalue()