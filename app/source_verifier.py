
import ollama
import json
import re


# ==========================================
# 1. Text Normalization
# ==========================================

def normalize_text(text):

    text = str(text).lower()

    text = re.sub(
        r"[^\w\s]",
        " ",
        text,
        flags=re.UNICODE
    )

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==========================================
# 2. Extract Retrieved Chunks
# ==========================================

def prepare_chunks(retrieved_chunks):

    prepared = []

    for chunk in retrieved_chunks or []:

        if not isinstance(chunk, dict):
            continue

        text = chunk.get("text", "")

        if not text:
            continue

        prepared.append({
            "text": str(text),
            "page_number": chunk.get("page_number", "Unknown"),
            "filename": chunk.get("filename", "Unknown document"),
            "document_id": chunk.get("document_id")
        })

    return prepared


# ==========================================
# 3. Parse LLM JSON
# ==========================================

def parse_json_response(response_text):

    response_text = re.sub(
        r"```(?:json)?|```",
        "",
        response_text
    ).strip()

    start = response_text.find("{")
    end = response_text.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("No valid JSON object found.")

    return json.loads(
        response_text[start:end + 1]
    )


# ==========================================
# 4. Extract Claims from Answer
# ==========================================

def extract_claims(answer):

    prompt = f"""
You are a strict factual claim extraction assistant.

Extract EVERY factual statement from the answer.

Rules:
1. Do not omit any factual statement.
2. Split different factual ideas into separate claims.
3. Include statements about execution order and conditions.
4. Include statements that may be incorrect.
5. Do not correct or rewrite the answer.
6. Ignore headings and code-only examples.
7. Return ONLY valid JSON.

Format:
{{
    "claims": [
        "First factual claim",
        "Second factual claim"
    ]
}}

Answer:
{answer}
"""

    try:

        response = ollama.generate(
            model="qwen2.5:3b",
            prompt=prompt,
            options={
                "num_gpu": 0,
                "temperature": 0
            }
        )

        data = parse_json_response(
            response["response"]
        )

        claims = data.get("claims", [])

        if isinstance(claims, list):

            return list(dict.fromkeys(
                str(claim).strip()
                for claim in claims
                if str(claim).strip()
            ))

    except Exception as error:

        print("Claim extraction error:", error)

    # Fallback

    sentences = re.split(
        r"(?<=[.!?])\s+",
        answer
    )

    return [
        sentence.strip()
        for sentence in sentences
        if len(sentence.strip()) > 15
    ]


# ==========================================
# 5. Verify Exact Evidence
# ==========================================

def find_evidence_match(evidence, chunks):

    if not evidence:
        return None

    normalized_evidence = normalize_text(evidence)

    if not normalized_evidence:
        return None

    for chunk in chunks:

        normalized_chunk = normalize_text(
            chunk["text"]
        )

        if normalized_evidence in normalized_chunk:

            return {
                "text": evidence,
                "page": chunk["page_number"],
                "filename": chunk["filename"],
                "document_id": chunk["document_id"],
                "score": 1.0
            }

    # No fuzzy match is accepted as an exact quotation.

    return None


# ==========================================
# 6. Ask LLM to Verify Claims
# ==========================================

def ask_verifier(claims, chunks):

    context_parts = []

    for chunk in chunks:

        context_parts.append(
            f"Document: {chunk['filename']}\n"
            f"Page {chunk['page_number']}:\n"
            f"{chunk['text']}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are a strict academic fact-checking assistant.

Verify every claim using ONLY the provided document context.

IMPORTANT RULES:

1. Evaluate the meaning of the complete claim.
2. Do not judge a claim as Supported just because it contains
   words that also appear in the document.
3. The evidence must logically support the entire claim.
4. If the document contradicts the claim, mark it Not Supported.
5. If only part of the claim is supported, mark it
   Partially Supported.
6. Do not use outside knowledge.
7. Do not assume information that is not explicitly supported.
8. Copy an exact quotation from the context as evidence.
9. Never invent or modify an evidence quotation.
10. If no exact supporting quotation exists, use an empty string.
11. Return one result for EVERY claim.
12. Keep the original claim text unchanged.

Return ONLY valid JSON:

{{
    "results": [
        {{
            "claim": "Original claim",
            "status": "Supported",
            "evidence": "Exact quotation"
        }}
    ]
}}

Allowed statuses:
- Supported
- Partially Supported
- Not Supported

Claims:
{json.dumps(claims, ensure_ascii=False)}

Document Context:
{context}
"""

    response = ollama.generate(
        model="qwen2.5:3b",
        prompt=prompt,
        options={
            "num_gpu": 0,
            "temperature": 0
        }
    )

    return parse_json_response(
        response["response"]
    )


# ==========================================
# 7. Main Verification Function
# ==========================================

def verify_answer(answer, retrieved_chunks):

    chunks = prepare_chunks(retrieved_chunks)

    if not answer or not answer.strip() or not chunks:

        return {
            "claims": [],
            "supported": 0,
            "partially_supported": 0,
            "not_supported": 0
        }

    claims = extract_claims(answer)

    if not claims:

        return {
            "claims": [],
            "supported": 0,
            "partially_supported": 0,
            "not_supported": 0
        }

    # Ask LLM to verify claims

    try:

        verification_data = ask_verifier(
            claims,
            chunks
        )

        llm_results = verification_data.get(
            "results",
            []
        )

        if not isinstance(llm_results, list):
            llm_results = []

    except Exception as error:

        print("Verification error:", error)

        llm_results = []

    # Match results using claim text, not list position.

    results_by_claim = {}

    for item in llm_results:

        if not isinstance(item, dict):
            continue

        claim_key = normalize_text(
            item.get("claim", "")
        )

        if claim_key:
            results_by_claim[claim_key] = item

    final_results = []

    for claim in claims:

        claim_key = normalize_text(claim)

        model_result = results_by_claim.get(
            claim_key,
            {}
        )

        model_status = model_result.get(
            "status",
            "Not Supported"
        )

        allowed_statuses = {
            "Supported",
            "Partially Supported",
            "Not Supported"
        }

        if model_status not in allowed_statuses:
            model_status = "Not Supported"

        model_evidence = model_result.get(
            "evidence",
            ""
        )

        # Evidence must be an exact quotation.

        evidence_match = find_evidence_match(
            model_evidence,
            chunks
        )

        # A claim without verified evidence
        # cannot be marked Supported.

        if evidence_match is None:

            final_status = "Not Supported"

        else:

            final_status = model_status

        if evidence_match is not None:

            evidence_text = evidence_match["text"]

            source_pages = [
                evidence_match["page"]
            ]

            source_files = [
                evidence_match["filename"]
            ]

            source_documents = [
                evidence_match["document_id"]
            ]

            match_score = 1.0

        else:

            evidence_text = "No supporting evidence found."

            source_pages = []
            source_files = []
            source_documents = []

            match_score = 0.0

        final_results.append({

            "claim": claim,

            "status": final_status,

            "model_status": model_status,

            "evidence": evidence_text,

            "source_pages": source_pages,

            "source_files": source_files,

            "source_documents": source_documents,

            "match_score": match_score,

            "evidence_verified": evidence_match is not None

        })

    # Count results

    supported_count = sum(
        1 for item in final_results
        if item["status"] == "Supported"
    )

    partial_count = sum(
        1 for item in final_results
        if item["status"] == "Partially Supported"
    )

    not_supported_count = sum(
        1 for item in final_results
        if item["status"] == "Not Supported"
    )

    return {

        "claims": final_results,

        "supported": supported_count,

        "partially_supported": partial_count,

        "not_supported": not_supported_count

    }
