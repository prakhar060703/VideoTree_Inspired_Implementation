# VideoTree QA for Egocentric Factory Videos

This repository implements and evaluates a VideoTree-style video question answering pipeline on factory floor videos. The system samples keyframes, embeds them with EVA-CLIP, organizes them into a hierarchical tree, retrieves question-relevant visual evidence, and uses a Groq-hosted LLaMA 3.1 model for captioning and final QA.

The current benchmark run reports **64.0% overall accuracy**, with **70.0% accuracy on medium questions** and **100.0% accuracy on hard questions**.

**The unusually high accuracy on medium and hard questions is primarily due to the LLM.** The VideoTree retrieval stage selects relevant coarse-to-fine evidence, but the medium and hard questions require interpretation, causal reasoning, workflow understanding, and domain inference. **The LLM converts the selected visual/caption evidence into answers by reasoning over context, not just by matching objects frame-by-frame.**

## Pipeline Flowchart

GitHub renders the following Mermaid diagram directly in this README.

```mermaid
flowchart TD
    A[Factory video files] --> B[Uniform keyframe sampling]
    B --> C[Frame preprocessing]
    C --> D[EVA-CLIP image embeddings]
    D --> E[Hierarchical VideoTree clustering]
    D --> F[CLIP-guided visual descriptors]
    F --> G[Groq LLaMA 3.1 keyframe captions]
    E --> H[Question embedding and relevance scoring]
    G --> H
    H --> I[Adaptive breadth expansion]
    I --> J[Relevance-guided depth expansion]
    J --> K[Coarse-to-fine selected evidence]
    K --> L[Groq LLaMA 3.1 QA reasoning]
    L --> M[Predicted answer]
    M --> N[Benchmark accuracy by difficulty]
```

## Why Medium and Hard Questions Perform Well

Easy questions often depend on small visual details such as exact colors, footwear, or small objects. These can be missed when only sparse keyframes are sampled or when captions are imperfect.

Medium and hard questions in this benchmark are more reasoning-heavy. They ask about workflow, process meaning, safety implications, product type, and monitoring interventions. The system performs well here because:

- VideoTree narrows the video into relevant evidence instead of sending all frames.
- Coarse-to-fine traversal preserves both scene-level context and detailed frames.
- Captions convert visual evidence into language that the QA model can reason over.
- **The LLM supplies the semantic and causal reasoning needed for medium and hard questions.**
- **The LLM can infer relationships such as ESD mats + matrix trays + cable-connected racks -> electronics testing, which pure visual matching would struggle to answer.**

## Current Benchmark Results

Results are from [`benchmark_results.json`](benchmark_results.json).

| Split | Correct | Total | Accuracy |
| --- | ---: | ---: | ---: |
| Overall | 16 | 25 | 64.0% |
| Easy | 4 | 10 | 40.0% |
| Medium | 7 | 10 | 70.0% |
| Hard | 5 | 5 | 100.0% |

![Benchmark accuracy](benchmark_accuracy.png)

## Repository Structure

```text
.
|-- factory051_videotree (1).ipynb      # Main notebook implementation
|-- factory051_benchmark_merged.json    # Multiple-choice benchmark dataset
|-- all_questions.json                  # Open-ended QA list with ground truth
|-- benchmark_results.json              # Latest MCQ benchmark results
|-- run_summary_20260430_090240.json    # End-to-end run summary
|-- qa_log_20260430_090240.txt          # Detailed QA log
|-- benchmark_accuracy.png              # Accuracy plot
|-- data/                               # Source factory videos
|-- frames/                             # Extracted keyframes
|-- captions/                           # Generated keyframe captions
|-- trees/                              # Saved VideoTree structures and plots
`-- qa_results/                         # Saved QA outputs
```

## Implemented Method

The notebook implements the following VideoTree requirements:

| Requirement | Implementation |
| --- | --- |
| Adaptive Breadth Expansion | Iterative traversal with stopping/pruning logic |
| Keyframe Captioning | Groq LLaMA 3.1 generates natural-language keyframe captions |
| Relevance Scoring | Cosine similarity between question embedding and tree centroids |
| Relevance-Guided Depth Expansion | Low-relevance branches are pruned before deeper traversal |
| Query-Adaptive Tree Traversal | Each question triggers a fresh traversal over the tree |
| Coarse-to-Fine QA Context | Selected evidence is ordered by tree depth before QA |

## Models

| Component | Model |
| --- | --- |
| Visual embedding | EVA-CLIP EVA02-B-16 |
| Caption generation | Groq `llama-3.1-8b-instant` |
| Question answering | Groq `llama-3.1-8b-instant` |

## Setup

Create a Python environment and install the notebook dependencies:

```bash
pip install opencv-python numpy pillow torch open-clip-torch scikit-learn groq matplotlib jupyter
```

Set your Groq API key before running the notebook:

```bash
set GROQ_API_KEY=your_api_key_here
```

On Linux or macOS:

```bash
export GROQ_API_KEY=your_api_key_here
```

Then open the notebook:

```bash
jupyter notebook "factory051_videotree (1).ipynb"
```

## How to Reproduce

1. Place the factory videos in `data/`.
2. Run the notebook cells in order.
3. The pipeline extracts keyframes into `frames/`.
4. Captions are written to `captions/`.
5. VideoTree JSON and visualizations are written to `trees/`.
6. QA outputs are written to `qa_results/`.
7. Benchmark summaries are saved as JSON and plotted as `benchmark_accuracy.png`.

## Notes

- The current benchmark result file evaluates `video_worker001` with 25 questions.
- The merged benchmark file contains metadata for 75 questions across three worker videos, with an easy/medium/hard distribution of 30/30/15.
- Generated videos, frames, captions, trees, logs, and model caches can become large, so they are covered by `.gitignore`.
