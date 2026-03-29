"""Configuration settings for the LDA topic modeling pipeline."""

# API Configuration
ORCID_ID = "0000-0002-6234-7267" // Dr Saiful Azad's ORCID ID
BASE_URL = f"https://api.openalex.org/works?filter=author.orcid:{ORCID_ID}"

# Processing Parameters
MAX_WORKERS = 5
REQUEST_TIMEOUT = 30
CHUNK_SIZE = 1000
MIN_CHUNK_WORDS = 50
MIN_TEXT_LENGTH = 1000
MIN_PROCESSED_LENGTH = 100

# Topic Modeling Parameters
MIN_TOPICS = 2
MAX_TOPICS = 8
LDA_PASSES = 20
LDA_ITERATIONS = 200
LDA_CHUNKSIZE = 2000
TOPIC_STEP = 2
LDA_WORKERS = 2 

# Dictionary Filtering
DICT_NO_BELOW = 5
DICT_NO_ABOVE = 0.5
DICT_KEEP_N = 10000

# Bigram/Trigram Parameters
BIGRAM_MIN_COUNT = 5
BIGRAM_THRESHOLD = 80
TRIGRAM_THRESHOLD = 80

# Output Files
OUTPUT_PAPERS_CSV = 'papers_with_topics.csv'
OUTPUT_SUMMARY_CSV = 'paper_summary.csv'
OUTPUT_TOPIC_DIST_CSV = 'topic_distribution.csv'
OUTPUT_MODEL = 'lda_model.model'
OUTPUT_DICT = 'dictionary.dict'
OUTPUT_VIS_HTML = 'lda_visualization.html'
OUTPUT_COHERENCE_PLOT = 'coherence_plot.png'
OUTPUT_PDF_REPORT = 'lda_report.pdf'

# Domain-specific stopwords
DOMAIN_STOPWORDS = {
    # Publishing / copyright noise
    "copyright", "rights", "reserved", "permission", "publisher",
    "license", "licensed", "openaccess",
    # Platforms / publishers
    "elsevier", "springer", "ieee", "acm", "wiley", "taylor", "francis",
    # Preprint / archive sources
    "preprint", "biorxiv", "medrxiv", "arxiv",
    # Identifiers
    "doi", "issn", "isbn", "pmid",
    # Document structure
    "figure", "fig", "table", "tab", "section", "appendix",
    "introduction", "conclusion", "discussion", "references",
    "bibliography", "abstract",
    # Citation patterns
    "et", "al", "author", "authors",
    # Formatting / layout noise
    "vol", "volume", "issue", "number", "pp", "page", "pages",
    "journal", "conference", "proceedings",
    # Generic academic filler
    "paper", "study", "work", "using", "used", "use",
    "proposed", "based",
    # Misc extraction artifacts
    "www", "http", "https", "com", "org",
    "email", "university", "department"
}

ALLOWED_SHORT_WORDS = {
    "ai", "ml", "dl", "nlp", "cnn", "rnn", "gan"
}