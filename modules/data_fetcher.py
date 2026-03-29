"""Module for fetching paper metadata from OpenAlex API."""

import requests
import pandas as pd
import time
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import config


class DataFetcher:
    """Handles fetching paper metadata from OpenAlex."""
    
    def __init__(self, base_url=config.BASE_URL):
        self.base_url = base_url
        self.session = self._create_session()
    
    @staticmethod
    def _create_session():
        """Create a requests session with retry logic."""
        session = requests.Session()
        retry = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504]
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount('http://', adapter)
        session.mount('https://', adapter)
        return session
    
    def fetch_all_papers(self):
        all_papers = []
        cursor = "*"
        seen_cursors = set()

        print("Fetching papers from OpenAlex...")

        while cursor and cursor not in seen_cursors:
            seen_cursors.add(cursor)
            url = f"{self.base_url}&cursor={cursor}"

            try:
                resp = self.session.get(url, timeout=config.REQUEST_TIMEOUT)
                resp.raise_for_status()
                response = resp.json()

                results = response.get('results', [])
                all_papers.extend(results)

                print(f"  Downloaded {len(all_papers)} papers so far...")

                cursor = response.get('meta', {}).get('next_cursor')
                time.sleep(getattr(config, "REQUEST_DELAY", 0.1))

            except Exception as e:
                print(f"  Error fetching: {e}")
                break

        if not all_papers:
            raise ValueError("No papers found! Check ORCID ID.")

        return self._process_papers(all_papers)
    
    @staticmethod
    def _process_papers(papers):
        """Process raw paper data into DataFrame."""
        df = pd.DataFrame(papers)
        print(f"Total papers retrieved: {len(df)}")
        
        # Extract PDF and landing page URLs
        print("\nExtracting PDF URLs...")
        df['pdf_url'] = df['best_oa_location'].apply(
            lambda x: x.get('pdf_url') if isinstance(x, dict) else None
        )
        df['landing_page'] = df['best_oa_location'].apply(
            lambda x: x.get('landing_page_url') if isinstance(x, dict) else None
        )
        
        # Extract title and year
        df['title'] = df['title'].fillna('Unknown Title')
        df['year'] = df['publication_year'].fillna(0).astype(int)
        
        # Filter papers with PDF URLs
        df_pdf = df.dropna(subset=['pdf_url']).copy()
        print(f"Found {len(df_pdf)} papers with PDF URLs")
        
        if len(df_pdf) == 0:
            raise ValueError("No PDFs available for download!")
        
        return df_pdf