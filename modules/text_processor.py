"""Module for text preprocessing and corpus creation."""

import re
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from gensim.corpora import Dictionary
from gensim.models import Phrases
from gensim.models.phrases import Phraser
import config


class TextProcessor:
    """Handles text preprocessing and corpus creation."""
    
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.stop_words.update(config.DOMAIN_STOPWORDS)
        self.lemmatizer = WordNetLemmatizer()
        self.dictionary = None
        self.corpus = None
        self.texts = None
    
    def _preprocess_text(self, text):
        """Preprocess a single text."""
        if not isinstance(text, str):
            return ""
        
        # Normalize
        text = text.lower()
        
        # Remove references / tail sections
        for keyword in ['references', 'bibliography', 'works cited', 'acknowledgment']:
            pattern = rf"\b{keyword}\b"
            match = re.search(pattern, text)
            if match:
                text = text[:match.start()]
                break
        
        # Remove URLs & emails
        text = re.sub(r'http\S+|www\S+', '', text)
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove numbers
        text = re.sub(r'\d+', '', text)
        
        # Keep only letters
        text = re.sub(r'[^a-z\s]', ' ', text)
        
        # Normalize whitespace
        text = ' '.join(text.split())
        
        # Tokenize + remove stopwords + lemmatize
        words = [
            self.lemmatizer.lemmatize(w, pos='v')
            for w in text.split()
            if (
                w not in self.stop_words
                and (len(w) > 3 or w in config.ALLOWED_SHORT_WORDS)
                and w.isalpha()
            )
        ]
        
        return ' '.join(words)
    
    def preprocess_chunks(self, df_chunks):
        """Preprocess all text chunks."""
        print("\nPreprocessing text...")
        
        df_chunks['processed_text'] = df_chunks['chunk_text'].apply(
            self._preprocess_text
        )
        
        # Filter out empty processed texts
        df_chunks = df_chunks[
            df_chunks['processed_text'].str.len() > config.MIN_PROCESSED_LENGTH
        ].copy()
        
        print(f"{len(df_chunks)} chunks after preprocessing")
        
        if len(df_chunks) < 5:
            raise ValueError("Not enough text chunks for topic modeling!")
        
        return df_chunks
    
    def create_corpus(self, df_chunks):
        """Create dictionary and corpus from processed texts."""
        print("\nCreating dictionary and corpus...")
        
        # Tokenize
        texts = [text.split() for text in df_chunks['processed_text']]
        
        # Build bigrams and trigrams
        print("Building bigrams and trigrams...")
        texts = self._build_ngrams(texts)
        
        print("Sample processed text with n-grams:")
        print(texts[0][:20])
        
        # Create dictionary
        self.dictionary = Dictionary(texts)
        print(f"Initial dictionary size: {len(self.dictionary)}")
        
        # Filter extremes
        self.dictionary.filter_extremes(
            no_below=config.DICT_NO_BELOW,
            no_above=config.DICT_NO_ABOVE,
            keep_n=config.DICT_KEEP_N
        )
        print(f"Filtered dictionary size: {len(self.dictionary)}")
        
        # Create corpus
        self.corpus = [self.dictionary.doc2bow(text) for text in texts]
        self.texts = texts
        
        print(f"Corpus created with {len(self.corpus)} documents")
        
        return self.dictionary, self.corpus, self.texts
    
    @staticmethod
    def _build_ngrams(texts):
        """Build bigrams and trigrams."""
        bigram = Phrases(
            texts, 
            min_count=config.BIGRAM_MIN_COUNT, 
            threshold=config.BIGRAM_THRESHOLD
        )
        trigram = Phrases(bigram[texts], threshold=config.TRIGRAM_THRESHOLD)
        
        bigram_mod = Phraser(bigram)
        trigram_mod = Phraser(trigram)
        
        return [trigram_mod[bigram_mod[text]] for text in texts]