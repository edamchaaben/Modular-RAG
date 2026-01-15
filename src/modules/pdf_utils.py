"""PDF utilities for advanced PDF processing and visualization"""

import fitz  # PyMuPDF
import io
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import numpy as np


class PDFProcessor:
    """Advanced PDF processing utilities"""
    
    def __init__(self):
        self.current_doc = None
        self.current_path = None
    
    def load_pdf(self, pdf_path: str):
        """Load a PDF document"""
        self.current_path = pdf_path
        self.current_doc = fitz.open(pdf_path)
        return self.current_doc
    
    def extract_specific_pages(
        self,
        pdf_path: str,
        page_numbers: List[int]
    ) -> List[Dict]:
        """
        Extract specific pages from PDF
        
        Args:
            pdf_path: Path to PDF file
            page_numbers: List of page numbers (0-indexed)
            
        Returns:
            List of dicts with page content and metadata
        """
        doc = fitz.open(pdf_path)
        pages_data = []
        
        for page_num in page_numbers:
            if page_num < len(doc):
                page = doc[page_num]
                pages_data.append({
                    'page_number': page_num,
                    'text': page.get_text(),
                    'width': page.rect.width,
                    'height': page.rect.height,
                    'rotation': page.rotation
                })
        
        doc.close()
        return pages_data
    
    def highlight_text_in_pdf(
        self,
        pdf_path: str,
        text_to_highlight: str,
        output_path: str,
        color: Tuple[float, float, float] = (1, 1, 0)  # Yellow
    ) -> bool:
        """
        Highlight specific text in PDF and save
        
        Args:
            pdf_path: Input PDF path
            text_to_highlight: Text to highlight
            output_path: Output PDF path
            color: RGB color tuple (0-1 range)
            
        Returns:
            True if successful
        """
        doc = fitz.open(pdf_path)
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            
            # Search for text
            text_instances = page.search_for(text_to_highlight)
            
            # Highlight each instance
            for inst in text_instances:
                highlight = page.add_highlight_annot(inst)
                highlight.set_colors(stroke=color)
                highlight.update()
        
        # Save highlighted PDF
        doc.save(output_path)
        doc.close()
        return True
    
    def extract_tables(self, pdf_path: str) -> List[Dict]:
        """
        Extract tables from PDF using pdfplumber
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            List of tables with metadata
        """
        try:
            import pdfplumber
            
            tables_data = []
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    tables = page.extract_tables()
                    
                    for table_idx, table in enumerate(tables):
                        if table:
                            tables_data.append({
                                'page': page_num,
                                'table_index': table_idx,
                                'data': table,
                                'num_rows': len(table),
                                'num_cols': len(table[0]) if table else 0
                            })
            
            return tables_data
        except ImportError:
            print("pdfplumber not installed. Install with: pip install pdfplumber")
            return []
    
    def generate_page_thumbnail(
        self,
        pdf_path: str,
        page_num: int,
        scale: float = 0.5
    ) -> bytes:
        """
        Generate thumbnail image for a specific page
        
        Args:
            pdf_path: Path to PDF file
            page_num: Page number (0-indexed)
            scale: Scale factor for thumbnail
            
        Returns:
            PNG image as bytes
        """
        doc = fitz.open(pdf_path)
        
        if page_num >= len(doc):
            doc.close()
            raise ValueError(f"Page {page_num} does not exist")
        
        page = doc[page_num]
        
        # Create pixmap (image) of page
        mat = fitz.Matrix(scale, scale)
        pix = page.get_pixmap(matrix=mat)
        
        # Convert to PNG bytes
        img_bytes = pix.tobytes("png")
        
        doc.close()
        return img_bytes
    
    def extract_images(self, pdf_path: str) -> List[Dict]:
        """
        Extract all images from PDF
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            List of images with metadata
        """
        doc = fitz.open(pdf_path)
        images_data = []
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            image_list = page.get_images()
            
            for img_idx, img in enumerate(image_list):
                xref = img[0]
                base_image = doc.extract_image(xref)
                
                images_data.append({
                    'page': page_num,
                    'image_index': img_idx,
                    'xref': xref,
                    'width': base_image.get('width'),
                    'height': base_image.get('height'),
                    'colorspace': base_image.get('colorspace'),
                    'ext': base_image.get('ext'),
                    'image_bytes': base_image.get('image')
                })
        
        doc.close()
        return images_data
    
    def get_page_text_with_positions(
        self,
        pdf_path: str,
        page_num: int
    ) -> List[Dict]:
        """
        Extract text with position information
        
        Args:
            pdf_path: Path to PDF file
            page_num: Page number (0-indexed)
            
        Returns:
            List of text blocks with positions
        """
        doc = fitz.open(pdf_path)
        
        if page_num >= len(doc):
            doc.close()
            raise ValueError(f"Page {page_num} does not exist")
        
        page = doc[page_num]
        blocks = page.get_text("dict")["blocks"]
        
        text_blocks = []
        for block in blocks:
            if "lines" in block:
                for line in block["lines"]:
                    for span in line["spans"]:
                        text_blocks.append({
                            'text': span['text'],
                            'bbox': span['bbox'],
                            'font': span['font'],
                            'size': span['size'],
                            'color': span['color']
                        })
        
        doc.close()
        return text_blocks
    
    def detect_sections(self, pdf_path: str, page_num: int) -> List[Dict]:
        """
        Detect sections in a page based on font size and style
        
        Args:
            pdf_path: Path to PDF file
            page_num: Page number (0-indexed)
            
        Returns:
            List of detected sections
        """
        text_blocks = self.get_page_text_with_positions(pdf_path, page_num)
        
        # Group by font size to detect headers
        sections = []
        current_section = None
        
        for block in text_blocks:
            # Headers typically have larger font size
            if block['size'] > 12:  # Threshold for header
                if current_section:
                    sections.append(current_section)
                
                current_section = {
                    'title': block['text'],
                    'content': [],
                    'bbox': block['bbox']
                }
            elif current_section:
                current_section['content'].append(block['text'])
        
        if current_section:
            sections.append(current_section)
        
        return sections
    
    def get_toc(self, pdf_path: str) -> List[Dict]:
        """
        Extract table of contents
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            List of TOC entries
        """
        doc = fitz.open(pdf_path)
        toc = doc.get_toc()
        doc.close()
        
        # Convert to structured format
        toc_entries = []
        for entry in toc:
            level, title, page = entry
            toc_entries.append({
                'level': level,
                'title': title,
                'page': page - 1  # Convert to 0-indexed
            })
        
        return toc_entries
