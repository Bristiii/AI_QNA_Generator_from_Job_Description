import re
import gradio as gr
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import torch
import nltk

# --- Pre-computation: Download necessary models/data ---
# Explicitly fetch the sentence tokenizer resources (popular may miss punkt_tab)
nltk.download("punkt", quiet=True)
# punkt_tab is required by newer NLTK builds for sent_tokenize in many environments
try:
    nltk.download("punkt_tab", quiet=True)
except Exception:
    # Some older mirrors/envs won't have punkt_tab as a separate package—ignore if unavailable
    pass

# --- Device Setup ---
device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# --- Load Fine-Tuned Question Generation Model ---
print("Loading Question Generation model...")
model_name = "valhalla/t5-base-qg-hl"   # QG model; works with "generate question:" prompts
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
print("Model loaded successfully!")

QUESTION_STARTERS = (
    "what", "who", "when", "where", "why", "how",
    "can", "could", "do", "does", "did", "describe",
    "explain", "tell", "which", "would", "have", "has", "is", "are"
)

def _split_into_items(text: str):
    """
    Robust split that respects both bullet/line items and normal sentences.
    """
    items = []
    for raw_line in text.splitlines():
        line = raw_line.strip(" \t•-–—*")  # trim common bullet chars
        if not line:
            continue
        # First, try sentence tokenization for that line
        for s in nltk.sent_tokenize(line):
            s = s.strip()
            if s:
                items.append(s)
    return items

def _clean_question(q: str) -> str:
    """
    Normalize/repair model outputs into neat interview questions.
    """
    if not q:
        return ""

    q = q.strip()

    # Remove stray leading punctuation or quotes
    q = q.lstrip("•*-–—:;•\"' ").strip()

    # If it already looks like a question, just ensure it ends with '?'
    if q and q[0].isalpha() and q.split()[0].lower() in QUESTION_STARTERS:
        return q.rstrip(" ?.!") + "?"

    # If it's a fragment like "Manage accounting assistants and bookkeepers"
    # or starts with a verb/word but not a wh-word, wrap it.
    # Example: "Manage accounting assistants..." -> "How do you manage accounting assistants...?"
    # Guard against one-word oddities.
    words = q.split()
    if len(words) >= 1:
        # Lowercase the first token for smoother glue
        first = words[0].lower()
        rest = " ".join(words[1:]).strip()
        core = (first + " " + rest).strip()
        if not core:
            core = q
        # Avoid double "to" or dangling punctuation
        core = core.strip(" .:-")
        # Prefer "How do you ..." over "How would you ..." for directness
        q = f"How do you {core}?"
        return q

    # Fallback
    return q.rstrip(" ?.!") + "?"

def _dedupe_preserve_order(seq):
    seen = set()
    out = []
    for s in seq:
        key = s.casefold().strip()
        if key and key not in seen:
            seen.add(key)
            out.append(s)
    return out

# --- Core Logic in a Function ---
def generate_questions(job_description: str):
    """
    Takes a job description, generates one interview-style question per sentence/bullet,
    then cleans, de-duplicates, and formats the output.
    """
    if not job_description or not job_description.strip():
        return "Please paste a job description to get started."

    items = _split_into_items(job_description)

    generated_questions = []
    for item in items:
        # Prompt tuned for this QG model family
        input_text = f"generate question: {item}"
        input_ids = tokenizer.encode(input_text, return_tensors="pt").to(device)

        outputs = model.generate(
            input_ids,
            max_length=72,
            num_beams=4,
            early_stopping=True,
            repetition_penalty=1.12,
            no_repeat_ngram_size=3
        )

        raw = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        cleaned = _clean_question(raw)
        if cleaned:
            generated_questions.append(cleaned)

    # De-duplicate while preserving order
    unique_questions = _dedupe_preserve_order(generated_questions)

    if not unique_questions:
        return "No questions could be generated. Try a longer or more detailed job description."

    # Numbered list
    return "\n".join(f"{i+1}. {q}" for i, q in enumerate(unique_questions))

# --- Gradio UI Definition ---
theme = gr.themes.Soft(primary_hue="blue", secondary_hue="sky")

demo = gr.Interface(
    fn=generate_questions,
    inputs=gr.Textbox(
        lines=18,
        label="Paste Job Description Here",
        placeholder="e.g., We are seeking a Machine Learning Engineer ..."
    ),
    outputs=gr.Textbox(
        lines=18,
        label="Generated Interview Questions"
    ),
    title="🤖 AI Interview Question Generator",
    description="Paste a job description and get a clean, de-duplicated list of interview questions.",
    theme=theme,
    allow_flagging="never"
)

# --- Launch the App ---
if __name__ == "__main__":
    demo.launch(debug=True)
