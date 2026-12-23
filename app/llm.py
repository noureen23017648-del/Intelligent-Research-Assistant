
import ollama


def generate_answer(question, context):

    prompt = f"""
    You are an intelligent research assistant.

    Answer the user's question using ONLY the provided context.

    If the answer is not available in the context,
    say that the information is not available in the uploaded documents.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    response = ollama.generate(
        model="qwen2.5:3b",
        prompt=prompt,
        options={
            "num_gpu": 0,
            "temperature": 0.2
        }
    )

    return response["response"]
