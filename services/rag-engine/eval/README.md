# RAG retrieval gold set

`gold.jsonl` holds 26 clinical questions the Cardiologist agent needs answered,
each labelled with the guideline (DOI) and the PDF page ranges that answer it.

Labels were set from the guidelines' own tables of contents and section
headings (journal page minus a fixed offset: heart failure 3597, endocarditis
3947; valvular disease from the section headings in the page text), not from
the retriever's output, so the retriever is not graded against itself.

Page metrics count a passage only when its document **and** page fall in a gold
range; document metrics only check the document. Run against a live stack:

```bash
python services/rag-engine/src/evaluate.py --base-url http://127.0.0.1:8003 \
    --gold-jsonl services/rag-engine/eval/gold.jsonl --top-k 4 \
    --output-json models/rag_eval.json
```
