# LLM Engineering Learning Portfolio

A collection of hands-on Jupyter notebooks exploring core building blocks used in LLM and GenAI applications. The notebooks cover document ingestion and chunking, embeddings and vector search, retrieval-augmented generation (RAG), basic RAG evaluation, model tokenization, 4-bit quantization, and audio-to-meeting-minutes generation.

> **Project scope:** These are learning prototypes and experiments, not production-deployed systems. The notebooks are shared to demonstrate implementation practice and understanding of LLM engineering concepts.

## Notebooks

| Notebook | What it covers | Main tools / concepts |
|---|---|---|
| [`01_rag_pipeline_and_evaluation.ipynb`](notebooks/01_rag_pipeline_and_evaluation.ipynb) | Loads a Markdown knowledge base, measures token counts, splits documents into overlapping chunks, creates embeddings, stores vectors in Chroma, retrieves context, generates answers, and explores retrieval / answer evaluation. | LangChain, Hugging Face Transformers, Sentence Transformers, Chroma, Gradio; chunk size / overlap; embeddings; retrieval; Precision@K, Recall@K, MRR, NDCG; LLM-as-a-judge |
| [`02_llm_tokenization_and_quantization.ipynb`](notebooks/02_llm_tokenization_and_quantization.ipynb) | Inspects tokenization and chat templates, loads a causal language model, explores its architecture and memory footprint, and demonstrates 4-bit NF4 quantization and streamed generation. | Transformers, PyTorch, Hugging Face, BitsAndBytes, NF4, `TextStreamer` |
| [`03_meeting_minutes_generation.ipynb`](notebooks/03_meeting_minutes_generation.ipynb) | Transcribes meeting audio with Whisper and passes the transcript to an instruction-tuned language model to generate structured meeting minutes, discussion points, takeaways, and action items. | Whisper, Hugging Face Transformers, Qwen, BitsAndBytes, 4-bit quantization |

## 1. RAG pipeline and evaluation

The RAG notebook downloads its sample Markdown knowledge base from the `week5/knowledge-base` directory of [ed-donner/llm_engineering](https://github.com/ed-donner/llm_engineering). See that repository for the original dataset and course context.\n\nThe RAG notebook follows this flow:

```text
Markdown knowledge base
        ↓
Document loading and metadata
        ↓
Recursive text splitting
        ↓
Hugging Face embeddings
        ↓
Chroma vector store
        ↓
Retriever
        ↓
LLM + retrieved context
        ↓
Answer
        ↓
Retrieval and answer evaluation
```

It also introduces two distinct evaluation layers:

- **Retrieval:** Precision@K, Recall@K, Mean Reciprocal Rank (MRR), and Normalized Discounted Cumulative Gain (NDCG).
- **Generated answer:** an LLM-as-a-judge prompt that scores accuracy, completeness, and relevance against a reference answer.

**Evaluation caveat:** The notebook's starter retrieval evaluator uses keyword matching as a proxy for relevance, not manually labelled ground-truth chunk IDs. Its starter test set is very small. Treat the metrics as an educational evaluation scaffold, not as a validated benchmark. Add representative questions, reference answers, and human-labelled relevant chunks before reporting performance numbers.

## 2. LLM tokenization and quantization

This notebook explores how text is converted into token IDs, how chat templates prepare model inputs, and how a causal language model generates subsequent tokens. It also loads a model with 4-bit BitsAndBytes quantization using NF4 and inspects the model structure and memory footprint.

## 3. Meeting minutes generation

This notebook demonstrates a two-stage workflow:

1. Convert meeting audio to text using the Whisper automatic-speech-recognition pipeline.
2. Prompt an instruction-tuned LLM to produce meeting minutes with a summary, discussion points, takeaways, and action items.

The notebook uses a sample meeting audio dataset. Review generated minutes against the original audio or transcript; speaker attribution, dates, attendees, and action-item ownership should not be assumed correct unless present in the source.

## Getting started

These notebooks were originally developed for a Google Colab-style environment, particularly where a CUDA GPU is available. They are not currently packaged as a single install-and-run Python application.

1. Clone this repository or download the notebooks.
2. Open a notebook in Google Colab or Jupyter.
3. Select a GPU runtime for the model-loading / quantization notebooks.
4. Install the dependencies required by that notebook.
5. Add any required Hugging Face credentials through the environment's secret manager (for example, Colab Secrets). Never paste tokens or API keys into a notebook or commit them to GitHub.
6. Run the notebook cells in order and review model / dataset access requirements.

### Important runtime notes

- The notebooks use Hugging Face model IDs. Some models may require accepting a model's access terms or authenticating with a Hugging Face token.
- The meeting-minutes notebook selects a Seattle audio file but its prompt describes the transcript as a Denver council meeting. Correct that prompt before presenting outputs, and verify any generated location/date/attendee details against the audio. It also selects a CUDA device directly; it needs adjustment to run on CPU or on a different runtime.
- Model downloads can be large and GPU memory requirements vary by model and runtime.
- Package versions and model APIs can change. If a notebook stops working, check the current library documentation and pin compatible versions before rerunning.
- Do not commit private datasets, credentials, generated personal data, or large model/vector-store artifacts.

## Repository structure

```text
llm-learning-portfolio/
├── README.md
└── notebooks/
    ├── 01_rag_pipeline_and_evaluation.ipynb
    ├── 02_llm_tokenization_and_quantization.ipynb
    └── 03_meeting_minutes_generation.ipynb
```

## What I learned

- How chunk size and overlap affect document preparation for retrieval.
- How embedding models map text into vectors and how a vector store supports similarity search.
- How to connect retrieval with an LLM to form a basic RAG question-answering flow.
- Why retrieval quality and answer quality should be evaluated separately.
- How tokenizers, chat templates, causal language models, and streamed generation fit together.
- How 4-bit NF4 quantization can reduce model memory requirements.
- How speech transcription can be combined with an LLM to produce structured meeting notes.

## Notes

This repository is a learning portfolio. The notebooks contain experiments and may need environment-specific adjustments before execution. The RAG evaluation code is an initial scaffold and should not be described as production-grade evaluation. No claim of production deployment or measured business impact is made here.
