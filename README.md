# Research-Paper-Topic-Modeling-Pipeline
An end-to-end pipeline for extracting and analyzing topics from research papers using LDA (Latent Dirichlet Allocation).

It automatically:

- Fetches research papers using an ORCID ID
- Downloads and processes PDFs
- Cleans and prepares text
- Trains topic models
- Generates insights and visualizations

Module Overview
- Data Fetcher
  Retrieves publication metadata using ORCID and filters valid PDF links.
- PDF Processor
  Downloads PDFs, extracts text, removes invalid content, and splits into chunks.
- Text Processor
  Cleans text, removes noise, applies lemmatization, and builds corpus.
- Topic Modeler
  Trains multiple LDA models, selects the best one using coherence score, and assigns topics.
- Visualizer
  Generates reports and saves outputs (HTML, PNG, PDF).


Features
- Automatic topic number selection (coherence-based)
- Parallel PDF processing
- Bigram & trigram support
- Custom stopwords
- Chunk-based document modeling
- Exportable visualizations (pyLDAvis, plots, reports)

Usage
- run 'python main.py'
- Make sure to configure your own ORCID ID and parameters in config.py before running.

Notes
- Requires a valid ORCID ID
- Only papers with accessible PDF URLs are processed
- Very short or invalid documents are automatically filtered
