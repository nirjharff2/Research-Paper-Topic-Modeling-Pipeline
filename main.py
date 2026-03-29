"""Main script for LDA topic modeling pipeline."""

import warnings
warnings.filterwarnings('ignore')

from modules import (
    DataFetcher,
    PDFProcessor,
    TextProcessor,
    TopicModeler,
    Visualizer
)


def main():
    """Run the complete LDA topic modeling pipeline."""
    
    # Step 1: Fetch papers from OpenAlex
    fetcher = DataFetcher()
    df_pdf = fetcher.fetch_all_papers()
    
    # Step 2: Download and extract PDFs
    pdf_processor = PDFProcessor()
    df_pdf = pdf_processor.process_pdfs(df_pdf)
    df_chunks = pdf_processor.create_chunks(df_pdf)
    
    # Step 3: Preprocess text and create corpus
    text_processor = TextProcessor()
    df_chunks = text_processor.preprocess_chunks(df_chunks)
    dictionary, corpus, texts = text_processor.create_corpus(df_chunks)
    
    # Step 4: Topic modeling
    topic_modeler = TopicModeler(dictionary, corpus, texts)
    optimal_topics, coherence_values = topic_modeler.find_optimal_topics()
    lda_model = topic_modeler.train_model()
    df_chunks = topic_modeler.assign_topics(df_chunks)
    topic_modeler.print_topics(df_chunks)
    topic_modeler.save_model()
    
    # Step 5: Visualization and reporting
    visualizer = Visualizer(lda_model, corpus, dictionary, df_chunks)
    visualizer.create_interactive_visualization()
    visualizer.plot_coherence(coherence_values)
    visualizer.save_results()
    visualizer.generate_pdf_report()
    
    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()