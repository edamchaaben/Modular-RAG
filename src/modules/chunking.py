"""Text chunking module with multiple chunking strategies"""

import re
from typing import List, Dict, Optional
from dataclasses import dataclass


@dataclass
class Chunk:
    """Represents a text chunk with metadata"""
    text: str
    metadata: Dict
    chunk_id: str
    
    def __repr__(self) -> str:
        return f"Chunk(id={self.chunk_id}, length={len(self.text)})"


class TextChunker:
    """Chunks text using various strategies"""
    
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        strategy: str = "fixed"
    ):
        """
        Initialize text chunker
        
        Args:
            chunk_size: Size of chunks in characters
            chunk_overlap: Overlap between chunks
            strategy: Chunking strategy (fixed, sentence, semantic)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = strategy
        
        if strategy not in ["fixed", "sentence", "semantic", "pdf_aware"]:
            raise ValueError(
                f"Invalid strategy: {strategy}. "
                "Must be one of: fixed, sentence, semantic, pdf_aware"
            )
    
    def chunk(
        self,
        text: str,
        metadata: Optional[Dict] = None
    ) -> List[Chunk]:
        """
        Chunk text using the configured strategy
        
        Args:
            text: Text to chunk
            metadata: Optional metadata to attach to chunks
            
        Returns:
            List of Chunk objects
        """
        metadata = metadata or {}
        
        if self.strategy == "fixed":
            return self._chunk_fixed(text, metadata)
        elif self.strategy == "sentence":
            return self._chunk_sentence(text, metadata)
        elif self.strategy == "semantic":
            return self._chunk_semantic(text, metadata)
        elif self.strategy == "pdf_aware":
            return self._chunk_pdf_aware(text, metadata)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")
    
    def _chunk_fixed(self, text: str, metadata: Dict) -> List[Chunk]:
        """
        Chunk text using fixed-size chunks with overlap
        
        Args:
            text: Text to chunk
            metadata: Metadata to attach
            
        Returns:
            List of chunks
        """
        chunks = []
        start = 0
        chunk_num = 0
        
        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end]
            
            # Create chunk metadata
            chunk_metadata = {
                **metadata,
                'chunk_num': chunk_num,
                'start_pos': start,
                'end_pos': end,
                'strategy': 'fixed'
            }
            
            # Create chunk
            chunk = Chunk(
                text=chunk_text.strip(),
                metadata=chunk_metadata,
                chunk_id=f"{metadata.get('doc_id', 'unknown')}_chunk_{chunk_num}"
            )
            
            if chunk.text:  # Only add non-empty chunks
                chunks.append(chunk)
            
            # Move to next chunk with overlap
            start = end - self.chunk_overlap
            chunk_num += 1
        
        return chunks
    
    def _chunk_sentence(self, text: str, metadata: Dict) -> List[Chunk]:
        """
        Chunk text by sentences, grouping to approximate chunk_size
        
        Args:
            text: Text to chunk
            metadata: Metadata to attach
            
        Returns:
            List of chunks
        """
        # Split into sentences using regex
        sentence_pattern = r'(?<=[.!?])\s+'
        sentences = re.split(sentence_pattern, text)
        
        chunks = []
        current_chunk = []
        current_size = 0
        chunk_num = 0
        
        for sentence in sentences:
            sentence_size = len(sentence)
            
            # If adding this sentence exceeds chunk_size, create a new chunk
            if current_size + sentence_size > self.chunk_size and current_chunk:
                chunk_text = ' '.join(current_chunk)
                
                chunk_metadata = {
                    **metadata,
                    'chunk_num': chunk_num,
                    'num_sentences': len(current_chunk),
                    'strategy': 'sentence'
                }
                
                chunk = Chunk(
                    text=chunk_text.strip(),
                    metadata=chunk_metadata,
                    chunk_id=f"{metadata.get('doc_id', 'unknown')}_chunk_{chunk_num}"
                )
                
                chunks.append(chunk)
                
                # Start new chunk with overlap (keep last sentence)
                if self.chunk_overlap > 0 and current_chunk:
                    current_chunk = [current_chunk[-1]]
                    current_size = len(current_chunk[-1])
                else:
                    current_chunk = []
                    current_size = 0
                
                chunk_num += 1
            
            current_chunk.append(sentence)
            current_size += sentence_size
        
        # Add remaining chunk
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            
            chunk_metadata = {
                **metadata,
                'chunk_num': chunk_num,
                'num_sentences': len(current_chunk),
                'strategy': 'sentence'
            }
            
            chunk = Chunk(
                text=chunk_text.strip(),
                metadata=chunk_metadata,
                chunk_id=f"{metadata.get('doc_id', 'unknown')}_chunk_{chunk_num}"
            )
            
            chunks.append(chunk)
        
        return chunks
    
    def _chunk_semantic(self, text: str, metadata: Dict) -> List[Chunk]:
        """
        Chunk text using semantic boundaries (paragraphs)
        
        Args:
            text: Text to chunk
            metadata: Metadata to attach
            
        Returns:
            List of chunks
        """
        # Split by paragraphs (double newlines)
        paragraphs = re.split(r'\n\s*\n', text)
        
        chunks = []
        current_chunk = []
        current_size = 0
        chunk_num = 0
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            paragraph_size = len(paragraph)
            
            # If paragraph alone exceeds chunk_size, split it
            if paragraph_size > self.chunk_size:
                # If we have accumulated content, save it first
                if current_chunk:
                    chunk_text = '\n\n'.join(current_chunk)
                    
                    chunk_metadata = {
                        **metadata,
                        'chunk_num': chunk_num,
                        'num_paragraphs': len(current_chunk),
                        'strategy': 'semantic'
                    }
                    
                    chunk = Chunk(
                        text=chunk_text.strip(),
                        metadata=chunk_metadata,
                        chunk_id=f"{metadata.get('doc_id', 'unknown')}_chunk_{chunk_num}"
                    )
                    
                    chunks.append(chunk)
                    chunk_num += 1
                    current_chunk = []
                    current_size = 0
                
                # Split large paragraph using fixed chunking
                sub_chunks = self._chunk_fixed(paragraph, metadata)
                for sub_chunk in sub_chunks:
                    sub_chunk.chunk_id = f"{metadata.get('doc_id', 'unknown')}_chunk_{chunk_num}"
                    sub_chunk.metadata['chunk_num'] = chunk_num
                    sub_chunk.metadata['strategy'] = 'semantic'
                    chunks.append(sub_chunk)
                    chunk_num += 1
                
                continue
            
            # If adding this paragraph exceeds chunk_size, create new chunk
            if current_size + paragraph_size > self.chunk_size and current_chunk:
                chunk_text = '\n\n'.join(current_chunk)
                
                chunk_metadata = {
                    **metadata,
                    'chunk_num': chunk_num,
                    'num_paragraphs': len(current_chunk),
                    'strategy': 'semantic'
                }
                
                chunk = Chunk(
                    text=chunk_text.strip(),
                    metadata=chunk_metadata,
                    chunk_id=f"{metadata.get('doc_id', 'unknown')}_chunk_{chunk_num}"
                )
                
                chunks.append(chunk)
                chunk_num += 1
                current_chunk = []
                current_size = 0
            
            current_chunk.append(paragraph)
            current_size += paragraph_size
        
        # Add remaining chunk
        if current_chunk:
            chunk_text = '\n\n'.join(current_chunk)
            
            chunk_metadata = {
                **metadata,
                'chunk_num': chunk_num,
                'num_paragraphs': len(current_chunk),
                'strategy': 'semantic'
            }
            
            chunk = Chunk(
                text=chunk_text.strip(),
                metadata=chunk_metadata,
                chunk_id=f"{metadata.get('doc_id', 'unknown')}_chunk_{chunk_num}"
            )
            
            chunks.append(chunk)
        
        return chunks
    
    def _chunk_pdf_aware(self, text: str, metadata: Dict) -> List[Chunk]:
        """
        PDF-aware chunking that preserves page boundaries and document structure
        
        Args:
            text: PDF text (may contain form feed characters for page breaks)
            metadata: Metadata including PDF-specific information
            
        Returns:
            List of chunks with PDF-aware metadata
        """
        chunks = []
        chunk_num = 0
        
        # Split by page (form feed character \x0c)
        pages = text.split('\x0c')
        
        for page_num, page_content in enumerate(pages):
            if not page_content.strip():
                continue
            
            # Detect sections within the page
            sections = self._detect_pdf_sections(page_content)
            
            if sections:
                # Chunk by sections
                for section in sections:
                    section_chunks = self._chunk_section(section, page_num, chunk_num, metadata)
                    chunks.extend(section_chunks)
                    chunk_num += len(section_chunks)
            else:
                # No sections detected, use paragraph-based chunking
                paragraphs = [p.strip() for p in page_content.split('\n\n') if p.strip()]
                
                current_chunk = []
                current_size = 0
                
                for paragraph in paragraphs:
                    para_size = len(paragraph)
                    
                    if current_size + para_size > self.chunk_size and current_chunk:
                        chunk_text = '\n\n'.join(current_chunk)
                        
                        chunk_metadata = {
                            **metadata,
                            'chunk_num': chunk_num,
                            'page': page_num + 1,
                            'strategy': 'pdf_aware',
                            'has_table': self._contains_table(chunk_text),
                            'has_figure': 'figure' in chunk_text.lower() or 'fig.' in chunk_text.lower()
                        }
                        
                        chunk = Chunk(
                            text=chunk_text,
                            metadata=chunk_metadata,
                            chunk_id=f"{metadata.get('doc_id', 'unknown')}_p{page_num+1}_c{chunk_num}"
                        )
                        chunks.append(chunk)
                        chunk_num += 1
                        current_chunk = []
                        current_size = 0
                    
                    current_chunk.append(paragraph)
                    current_size += para_size
                
                # Add remaining content
                if current_chunk:
                    chunk_text = '\n\n'.join(current_chunk)
                    
                    chunk_metadata = {
                        **metadata,
                        'chunk_num': chunk_num,
                        'page': page_num + 1,
                        'strategy': 'pdf_aware',
                        'has_table': self._contains_table(chunk_text),
                        'has_figure': 'figure' in chunk_text.lower() or 'fig.' in chunk_text.lower()
                    }
                    
                    chunk = Chunk(
                        text=chunk_text,
                        metadata=chunk_metadata,
                        chunk_id=f"{metadata.get('doc_id', 'unknown')}_p{page_num+1}_c{chunk_num}"
                    )
                    chunks.append(chunk)
                    chunk_num += 1
        
        return chunks
    
    def _detect_pdf_sections(self, page_text: str) -> List[Dict]:
        """
        Detect sections in PDF page based on formatting patterns
        
        Args:
            page_text: Text from a single PDF page
            
        Returns:
            List of detected sections
        """
        lines = page_text.split('\n')
        sections = []
        current_section = None
        
        for line in lines:
            line_stripped = line.strip()
            
            if not line_stripped:
                continue
            
            # Heuristic: Headers are typically short, may contain numbers, and end with colon or are all caps
            is_header = (
                len(line_stripped) < 100 and
                (line_stripped.endswith(':') or 
                 line_stripped.isupper() or
                re.match(r'^\d+\.?\s+[A-Z]', line_stripped)  # Numbered headers
                )
            )
            
            if is_header:
                if current_section:
                    sections.append(current_section)
                
                current_section = {
                    'title': line_stripped,
                    'content': []
                }
            elif current_section:
                current_section['content'].append(line_stripped)
        
        if current_section:
            sections.append(current_section)
        
        return sections
    
    def _chunk_section(self, section: Dict, page_num: int, start_chunk_num: int, metadata: Dict) -> List[Chunk]:
        """
        Chunk a single section
        
        Args:
            section: Section dictionary with title and content
            page_num: Page number
            start_chunk_num: Starting chunk number
            metadata: Base metadata
            
        Returns:
            List of chunks for this section
        """
        chunks = []
        section_text = ' '.join(section['content'])
        
        # If section is small enough, keep as single chunk
        if len(section_text) <= self.chunk_size:
            chunk_metadata = {
                **metadata,
                'chunk_num': start_chunk_num,
                'page': page_num + 1,
                'section_title': section['title'],
                'strategy': 'pdf_aware',
                'has_table': self._contains_table(section_text),
                'has_figure': 'figure' in section_text.lower()
            }
            
            chunk = Chunk(
                text=f"{section['title']}\n\n{section_text}",
                metadata=chunk_metadata,
                chunk_id=f"{metadata.get('doc_id', 'unknown')}_p{page_num+1}_c{start_chunk_num}"
            )
            chunks.append(chunk)
        else:
            # Split large section
            sub_chunks = self._chunk_fixed(section_text, metadata)
            for i, sub_chunk in enumerate(sub_chunks):
                sub_chunk.metadata.update({
                    'page': page_num + 1,
                    'section_title': section['title'],
                    'strategy': 'pdf_aware'
                })
                sub_chunk.chunk_id = f"{metadata.get('doc_id', 'unknown')}_p{page_num+1}_c{start_chunk_num + i}"
                chunks.append(sub_chunk)
        
        return chunks
    
    def _contains_table(self, text: str) -> bool:
        """
        Detect if text likely contains a table
        
        Args:
            text: Text to check
            
        Returns:
            True if table detected
        """
        # Simple heuristics for table detection
        lines = text.split('\n')
        
        # Look for pipe-delimited content or aligned columns
        pipe_count = sum(1 for line in lines if '|' in line)
        if pipe_count >= 3:  # At least 3 lines with pipes
            return True
        
        # Look for tab-separated values
        tab_count = sum(1 for line in lines if '\t' in line)
        if tab_count >= 3:
            return True
        
        return False