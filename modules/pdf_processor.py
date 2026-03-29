"""Module for downloading and extracting text from PDFs."""

import requests
import io
import fitz
import pandas as pd
import concurrent.futures
from tqdm import tqdm
import config


class PDFProcessor:
    """Handles PDF download and text extraction."""
    
    @staticmethod
    def download_and_extract(pdf_url):
        """Download PDF and extract text."""
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(
                pdf_url,
                timeout=config.REQUEST_TIMEOUT,
                headers=headers
            )
            response.raise_for_status()
            
            pdf_bytes = io.BytesIO(response.content)
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            
            # Extract text from all pages
            text = " ".join([page.get_text() for page in doc])
            doc.close()
            
            return text.strip() if text.strip() else None
        
        except Exception:
            return None
    
    def process_pdfs(self, df):
        """Process all PDFs in parallel."""
        print("\nDownloading and extracting PDFs...")
        
        pdf_urls = df['pdf_url'].tolist()
        
        # 🔧 FIX: preserve ordering using index mapping
        texts = [None] * len(pdf_urls)
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as executor:
            futures = {
                executor.submit(self.download_and_extract, url): idx
                for idx, url in enumerate(pdf_urls)
            }
            
            for future in tqdm(
                concurrent.futures.as_completed(futures),
                total=len(pdf_urls),
                desc="  Processing PDFs"
            ):
                idx = futures[future]
                try:
                    texts[idx] = future.result()
                except Exception:
                    texts[idx] = None
        
        df['full_text'] = texts
        df = df.dropna(subset=['full_text']).copy()
        
        print(f"  Successfully extracted {len(df)} full texts")
        
        if len(df) == 0:
            raise ValueError("No valid PDFs extracted!")
        
        return self._filter_valid_texts(df)
    
    @staticmethod
    def _is_valid_text(text):
        """Check if extracted text is valid."""
        if not isinstance(text, str):
            return False
        
        text_lower = text.lower()
        invalid_keywords = [
            "access denied", "forbidden", "enable javascript",
            "requested url was rejected", "you don't have permission"
        ]
        
        if any(kw in text_lower for kw in invalid_keywords):
            return False
        
        if len(text) < config.MIN_TEXT_LENGTH:
            return False
        
        return True
    
    def _filter_valid_texts(self, df):
        """Filter out invalid/short texts."""
        print("\nFiltering valid texts...")
        
        df = df[df['full_text'].apply(self._is_valid_text)].copy()
        
        print(f"{len(df)} papers passed validation")
        return df
    
    @staticmethod
    def chunk_text(text, chunk_size=config.CHUNK_SIZE):
        """Split text into chunks."""
        words = text.split()
        
        if len(words) <= chunk_size:
            return [text]
        
        chunks = []
        for i in range(0, len(words), chunk_size):
            chunk = ' '.join(words[i:i + chunk_size])
            if len(chunk.split()) > config.MIN_CHUNK_WORDS:
                chunks.append(chunk)
        
        return chunks
    
    def create_chunks(self, df):
        """Create text chunks from documents."""
        print("\nChunking texts...")
        
        df['chunks'] = df['full_text'].apply(self.chunk_text)
        df_chunks = df.explode('chunks').rename(columns={'chunks': 'chunk_text'})
        df_chunks = df_chunks.reset_index(drop=True)
        
        print(f"Created {len(df_chunks)} chunks from {len(df)} papers")
        return df_chunks