# Textile AI Copilot

An AI-powered business analytics assistant for home-textile retailers.

Textile AI Copilot is a demonstration MVP combining interactive dashboards, Python-based business analytics, LLM tool calling, and retrieval-augmented generation (RAG). It helps users explore simulated retail data and ask business questions in natural language.

> **Project status:** Demonstration MVP. The included business data is synthetic, not real store data. This is a local prototype without production authentication, role-based access control, or multi-store data isolation.

## Features

- Business overview of key operating metrics.
- Product-level sales, contribution profit, and refund-rate analysis.
- Monthly trend and sales-channel comparisons.
- Natural-language AI business assistant.
- LLM tool calling to execute Python analytics functions.
- RAG retrieval using BGE embeddings and ChromaDB.

## Technology stack

| Technology | Purpose |
|---|---|
| Streamlit | Web interface and dashboards |
| Pandas / NumPy | Data processing and metric calculations |
| Plotly | Interactive charts |
| Zhipu GLM API | Natural-language understanding, tool selection, and response generation |
| OpenAI Python SDK | OpenAI-compatible API client |
| Sentence Transformers | Embeddings with `BAAI/bge-small-zh-v1.5` |
| ChromaDB | Persistent vector storage and retrieval |

**Implementation note:** The Agent uses a custom OpenAI-compatible tool-calling loop. LangGraph is not integrated.

## Architecture

```text
                 Streamlit application
                 /                   \
        Dashboard pages           AI assistant
               |                       |
       Pandas analytics          Zhipu GLM API
                                       |
                              Custom Agent loop
                                       |
                         +-------------+-------------+
                         |                           |
                  Analytics tools                RAG tool
                         |                           |
                    CSV + Pandas             BGE embeddings
                                                     |
                                                  ChromaDB
```

The language model interprets questions, selects tools, and explains results. Deterministic business calculations are performed by Python/Pandas.

## Project structure

```text
Textile-AI-Copilot/
├── data/
│   ├── customers.csv
│   ├── orders.csv
│   └── products.csv
├── knowledge_base/
│   └── textile_knowledge.json
├── app.py
├── agent.py
├── agent_tools.py
├── data_analysis.py
├── generate_data.py
├── rag.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

The local `chroma_db/` vector database is generated from `knowledge_base/` and does not need to be committed. Do not commit `.env`, `.venv/`, `Old_all_version/`, `chroma_test_db/`, or Python cache files.

## Dataset

The synthetic dataset covers **August–October 2026**:

- 150 customer records
- 20 products
- 500 orders
- 746 order-line records
- 109 customers with purchases

Files:
- `customers.csv`: customer attributes
- `products.csv`: product attributes, costs, and selling prices
- `orders.csv`: order-line transactions, quantities, refunds, and channels

These records are simulated for demonstration and functional testing. They are not real store records or representative industry benchmarks.

### Metric definitions

- **Net quantity** = purchased quantity − refunded quantity
- **Gross sales** = actual price × purchased quantity
- **Net sales** = actual price × net quantity
- **Contribution profit** = net sales − product cost for net quantity
- **Refund rate** = refunded quantity ÷ purchased quantity
- **Contribution profit margin** = contribution profit ÷ net sales

Contribution profit excludes rent, labor, marketing, and other operating expenses. It is not equivalent to store-level net profit.

## Requirements

- Python 3.10 (developed with Python 3.10.1).
- A Zhipu AI API key for the AI assistant.
- Internet access on first use to download the embedding model, unless it is already cached.

## Setup

### 1. Clone the repository

Replace `<your-username>` with your GitHub username:

```bash
git clone https://github.com/<your-username>/Textile-AI-Copilot.git
cd Textile-AI-Copilot
```

### 2. Create a virtual environment and install dependencies

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 3. Configure the API key

Create `.env` in the project root:

```env
ZHIPU_API_KEY=your_zhipu_api_key
```

Keep the real `.env` private. Commit only a placeholder `.env.example`, never your actual key.

### 4. Build the local vector database

The source knowledge documents are in `knowledge_base/`. Build the ChromaDB collection:

```bash
python rag.py
```

This creates the local `chroma_db/` directory and stores document embeddings. On first use, Sentence Transformers downloads `BAAI/bge-small-zh-v1.5`; the model is cached locally for later use.

### 5. Run the application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Example questions

- 最近三个月哪个渠道的经营表现最好？
- 哪些商品的退款率较高？
- 羽绒被为什么可能出现较高的退款率？请结合家纺行业知识分析。
- 羽绒被 P006 的退款率是多少？结合知识库分析可能原因，并区分数据事实和推测。

## Functional checks

The MVP has been manually tested with representative questions for:

1. Structured-data analysis: the Agent selected the channel-performance tool.
2. Knowledge retrieval: the Agent selected the textile-knowledge RAG tool.
3. Combined analysis: the Agent invoked both a product-performance tool and the RAG retrieval tool.

These checks demonstrate the intended workflow on the included synthetic data; they are not production-scale benchmarks.

## Limitations

- The dataset is synthetic, not real store data.
- The knowledge base is a small demonstration collection, not an authoritative quality standard or inspection report.
- The dataset does not include refund reasons, customer satisfaction, marketing expenses, rent, or labor costs.
- The application is a local MVP without production authentication, role-based permissions, or multi-store data isolation.
- AI-generated recommendations should be checked against actual business records before operational use.

## Future improvements

- Integrate authorized POS or ERP data sources.
- Capture and analyze refund reasons.
- Extend customer, product, and channel analysis.
- Add authentication, role-based permissions, and multi-store data isolation.
- Improve knowledge-base management and retrieval evaluation.
- Add automated tests and deployment configuration.

## License

No open-source license has been assigned. All rights are reserved unless a license is added to this repository.
