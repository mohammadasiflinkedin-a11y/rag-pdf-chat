import time
from rag import ask

questions = [
    "What are the main goals of AI research?",
    "What is machine learning?",
    "What is an artificial neural network?",
    "What is artificial general intelligence?",
    "What is reinforcement learning?",
    "What is natural language processing?",
    "What are the risks of AI?",
    "What is the Turing test?",
    "What is the capital of France?",          # not in document
    "Who won the 2022 FIFA World Cup?",        # not in document
]

rows = []
for q in questions:
    try:
        answer, pages_used = ask(q)
    except Exception as e:
        answer, pages_used = f"ERROR: {e}", []
    answer = answer.replace("\n", " ").replace("|", "/")
    rows.append(f"| {q} | {answer} | {pages_used} |  |")
    print("Done:", q)
    time.sleep(2)  # avoid free-tier rate limits

with open("evaluation_results.md", "w") as f:
    f.write("| Question | Answer | Pages | Correct? |\n")
    f.write("|---|---|---|---|\n")
    f.write("\n".join(rows))

print("\nSaved to evaluation_results.md")