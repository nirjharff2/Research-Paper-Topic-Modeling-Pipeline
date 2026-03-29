"""Module for LDA topic modeling."""

import pandas as pd
from gensim.models import LdaModel, CoherenceModel, LdaMulticore
from tqdm import tqdm
import config


class TopicModeler:
    """Handles LDA topic modeling."""
    
    def __init__(self, dictionary, corpus, texts):
        self.dictionary = dictionary
        self.corpus = corpus
        self.texts = texts
        self.lda_model = None
        self.optimal_topics = None
    
    def find_optimal_topics(self, min_docs=20):
        """Find optimal number of topics using coherence score."""
        print("\nFinding optimal number of topics...")
        
        if len(self.corpus) < min_docs:
            self.optimal_topics = max(2, min(5, len(self.corpus) // 2))
            print(f"  ⚠ Using default {self.optimal_topics} topics (not enough data)")
            return self.optimal_topics, []
        
        limit = min(config.MAX_TOPICS, max(config.MIN_TOPICS + 1, len(self.corpus) // 3))
        step = getattr(config, "TOPIC_STEP", 1)
        
        coherence_values, topic_range = self._compute_coherence_values(
            start=config.MIN_TOPICS,
            limit=limit,
            step=step
        )
        
        best_index = coherence_values.index(max(coherence_values))
        self.optimal_topics = topic_range[best_index]
        
        print(f"  ✓ Optimal number of topics: {self.optimal_topics}")
        
        return self.optimal_topics, coherence_values
    
    def _compute_coherence_values(self, start, limit, step):
        """Compute coherence scores for different topic numbers."""
        coherence_values = []
        topic_range = list(range(start, limit + 1, step))
        
        for num_topics in tqdm(topic_range, desc="  Testing topics"):
            try:
                model = LdaMulticore(
                    corpus=self.corpus,
                    id2word=self.dictionary,
                    num_topics=num_topics,
                    random_state=42,
                    passes=5,
                    workers=getattr(config, "LDA_WORKERS", 2),
                    alpha='asymmetric'
                )
                
                coherence_model = CoherenceModel(
                    model=model,
                    texts=self.texts,
                    dictionary=self.dictionary,
                    coherence='c_v'
                )
                
                coherence_values.append(coherence_model.get_coherence())
            
            except Exception:
                coherence_values.append(0)
        
        return coherence_values, topic_range
    
    def train_model(self, num_topics=None):
        """Train LDA model."""
        if num_topics is None:
            if self.optimal_topics is None:
                self.find_optimal_topics()
            num_topics = self.optimal_topics
        
        print(f"\nTraining LDA model with {num_topics} topics...")
        
        try:
            self.lda_model = LdaMulticore(
                corpus=self.corpus,
                id2word=self.dictionary,
                num_topics=num_topics,
                random_state=42,
                passes=config.LDA_PASSES,
                iterations=config.LDA_ITERATIONS,
                workers=getattr(config, "LDA_WORKERS", 2),
                alpha='asymmetric',
                eta='auto',
                chunksize=config.LDA_CHUNKSIZE,
                eval_every=None
            )
        except Exception:
            # Fallback to single-core if multicore fails
            self.lda_model = LdaModel(
                corpus=self.corpus,
                id2word=self.dictionary,
                num_topics=num_topics,
                random_state=42,
                passes=config.LDA_PASSES,
                iterations=config.LDA_ITERATIONS,
                alpha='asymmetric',
                eta='auto',
                chunksize=config.LDA_CHUNKSIZE,
                eval_every=None
            )
        
        print("Model training complete!")
        return self.lda_model
    
    def assign_topics(self, df_chunks):
        """Assign topics to documents."""
        print("\n🏷 Assigning topics to documents...")
        
        topic_assignments = []
        topic_distributions = []
        
        for doc in tqdm(self.corpus, desc="  Processing documents"):
            try:
                topics = self.lda_model.get_document_topics(doc)
                
                if topics:
                    dominant_topic = max(topics, key=lambda x: x[1])[0]
                    topic_assignments.append(dominant_topic)
                    topic_distributions.append(dict(topics))
                else:
                    topic_assignments.append(-1)
                    topic_distributions.append({})
            
            except Exception:
                topic_assignments.append(-1)
                topic_distributions.append({})
        
        df_chunks['dominant_topic'] = topic_assignments
        df_chunks['topic_distribution'] = topic_distributions
        
        return df_chunks
    
    def print_topics(self, df_chunks):
        """Print topic summary."""
        print("\nTopic Summary:")
        print("=" * 80)
        
        for idx, topic in self.lda_model.print_topics(-1):
            print(f'\nTopic {idx}:')
            print(f'   {topic}')
            
            count = (df_chunks['dominant_topic'] == idx).sum()
            percentage = (count / len(df_chunks)) * 100 if len(df_chunks) > 0 else 0
            
            print(f'   {count} chunks ({percentage:.1f}%)')
        
        print("\n" + "=" * 80)
    
    def save_model(self):
        """Save model and dictionary."""
        self.lda_model.save(config.OUTPUT_MODEL)
        self.dictionary.save(config.OUTPUT_DICT)
        
        print(f"Saved model to '{config.OUTPUT_MODEL}'")
        print(f"Saved dictionary to '{config.OUTPUT_DICT}'")