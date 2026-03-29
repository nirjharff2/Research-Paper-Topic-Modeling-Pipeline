import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pyLDAvis.gensim_models as gensimvis
import pyLDAvis
import textwrap
import config

class Visualizer:
    """Streamlined visualization for LDA: coherence, pyLDAvis HTML, PDF report."""
    
    def __init__(self, lda_model, corpus, dictionary, df_chunks):
        self.lda_model = lda_model
        self.corpus = corpus
        self.dictionary = dictionary
        self.df_chunks = df_chunks

    def create_interactive_visualization(self):
        """Generate interactive pyLDAvis HTML."""
        print("\nCreating interactive visualization...")
        try:
            vis_data = gensimvis.prepare(
                self.lda_model, 
                self.corpus, 
                self.dictionary, 
                sort_topics=False
            )
            pyLDAvis.save_html(vis_data, config.OUTPUT_VIS_HTML)
            print(f"Saved interactive visualization to '{config.OUTPUT_VIS_HTML}'")
        except Exception as e:
            print(f"Could not create visualization: {e}")

    @staticmethod
    def plot_coherence(coherence_values, start=config.MIN_TOPICS):
        """Plot and save coherence score chart."""
        if not coherence_values:
            return
        plt.figure(figsize=(10, 5))
        x = range(start, len(coherence_values) + start)
        plt.plot(x, coherence_values, marker='o')
        plt.xlabel("Number of Topics")
        plt.ylabel("Coherence Score")
        plt.title("Topic Coherence vs Number of Topics")
        plt.grid(True)
        plt.savefig(config.OUTPUT_COHERENCE_PLOT, dpi=300, bbox_inches='tight')
        print(f"Saved coherence plot to '{config.OUTPUT_COHERENCE_PLOT}'")
        plt.close()

    def generate_pdf_report(self):
        """Generate a beginner-friendly PDF report."""
        print("\nGenerating PDF report...")
        with PdfPages(config.OUTPUT_PDF_REPORT) as pdf:
            self._create_title_page(pdf)
            self._create_topic_summary_pages(pdf)
            self._create_top_words_charts(pdf)
            self._create_sample_documents_pages(pdf)
        print(f"Saved PDF report as '{config.OUTPUT_PDF_REPORT}'")

    # ---- PDF Pages ----
    def _create_title_page(self, pdf):
        plt.figure(figsize=(11, 8))
        plt.text(0.5, 0.7, "LDA Topic Modeling Report", ha='center', fontsize=22, weight='bold')
        plt.text(0.5, 0.55, f"Total Documents: {len(self.df_chunks)}", ha='center', fontsize=14)
        plt.text(0.5, 0.45, f"Number of Topics: {self.lda_model.num_topics}", ha='center', fontsize=14)
        plt.axis('off')
        pdf.savefig()
        plt.close()

    def _create_topic_summary_pages(self, pdf):
        plt.figure(figsize=(11, 8))
        y_pos = 0.9
        for idx, topic in self.lda_model.print_topics(-1):
            count = (self.df_chunks['dominant_topic'] == idx).sum()
            percentage = (count / len(self.df_chunks)) * 100
            text = f"Topic {idx} ({count} chunks, {percentage:.1f}%): {topic}"
            wrapped_text = "\n".join(textwrap.wrap(text, width=120))
            plt.text(0.01, y_pos, wrapped_text, fontsize=10, verticalalignment='top')
            y_pos -= 0.12 * (wrapped_text.count('\n') + 1)

            if y_pos < 0.05:
                pdf.savefig()
                plt.close()
                plt.figure(figsize=(11, 8))
                y_pos = 0.9

        plt.axis('off')
        pdf.savefig()
        plt.close()

    def _create_top_words_charts(self, pdf):
        for idx in range(self.lda_model.num_topics):
            plt.figure(figsize=(10, 6))
            words_probs = self.lda_model.show_topic(idx, topn=10)
            words = [w for w, _ in words_probs]
            probs = [p for _, p in words_probs]
            plt.barh(words, probs, color='skyblue')
            plt.gca().invert_yaxis()
            plt.title(f"Top Words for Topic {idx}", fontsize=14)
            plt.xlabel("Probability")
            pdf.savefig()
            plt.close()

    def _create_sample_documents_pages(self, pdf):
        for idx in range(self.lda_model.num_topics):
            plt.figure(figsize=(11, 8))
            sample_docs = self.df_chunks[self.df_chunks['dominant_topic'] == idx].head(3)
            y_pos = 0.9
            plt.text(0.01, y_pos, f"Topic {idx} Sample Documents:", fontsize=14, weight='bold')
            y_pos -= 0.08
            for _, row in sample_docs.iterrows():
                text = row['chunk_text'][:1000].replace('\n', ' ')  # limit to 1000 chars
                wrapped_text = "\n".join(textwrap.wrap(text, width=120))
                plt.text(0.01, y_pos, f"- {wrapped_text}", fontsize=10, verticalalignment='top')
                y_pos -= 0.06 * (wrapped_text.count('\n') + 1)
                if y_pos < 0.05:
                    pdf.savefig()
                    plt.close()
                    plt.figure(figsize=(11, 8))
                    y_pos = 0.9
            plt.axis('off')
            pdf.savefig()
            plt.close()