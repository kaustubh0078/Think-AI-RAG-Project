import json
import sys
import os

# Add project root to path so we can import from backend
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from backend.rag import rag_chain, retriever

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Initialize a separate LLM for evaluation
gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
model_name = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
eval_llm = ChatGoogleGenerativeAI(model=model_name, temperature=0, google_api_key=gemini_key)

# Prompts for LLM-as-a-judge

retrieval_eval_prompt = PromptTemplate.from_template(
    "Evaluate if the retrieved context is relevant to the question.\n"
    "Question: {question}\nContext: {context}\n"
    "Score 1 if relevant, 0 if not relevant. Provide only the number."
)

groundedness_eval_prompt = PromptTemplate.from_template(
    "Evaluate if the generated answer is fully supported by the provided context (no hallucination).\n"
    "Context: {context}\nAnswer: {answer}\n"
    "Score 1 if fully grounded, 0 if it contains hallucinations or outside knowledge. Provide only the number."
)

answer_eval_prompt = PromptTemplate.from_template(
    "Evaluate if the generated answer correctly addresses the question.\n"
    "Question: {question}\nAnswer: {answer}\n"
    "Score 1 if helpful and correct, 0 if not. Provide only the number."
)

def evaluate_system():
    with open('evaluation/test_set.json', 'r') as f:
        test_set = json.load(f)

    results = []
    total_retrieval_score = 0
    total_groundedness_score = 0
    total_answer_score = 0
    total_ood_correct = 0

    print("Starting evaluation...")

    for i, item in enumerate(test_set):
        question = item['question']
        q_type = item['type']
        print(f"\nProcessing [{i+1}/{len(test_set)}]: {question}")

        # Get context
        docs = retriever.invoke(question)
        context = "\n\n".join(doc.page_content for doc in docs)

        # Get answer
        answer = rag_chain.invoke(question)

        # Evaluate Out-Of-Domain
        if q_type == 'out-of-domain':
            if "outside my knowledge base" in answer.lower() or "don't have enough information" in answer.lower() or "sorry" in answer.lower():
                print("-> Out-of-domain correctly rejected.")
                total_ood_correct += 1
            else:
                print("-> FAILED: Out-of-domain was not rejected properly.")
            continue
        
        # Evaluate In-Domain
        try:
            # Evaluate Retrieval
            retrieval_score_str = (retrieval_eval_prompt | eval_llm | StrOutputParser()).invoke({"question": question, "context": context}).strip()
            retrieval_score = int(retrieval_score_str)
        except:
            retrieval_score = 0
        
        try:
            # Evaluate Groundedness
            grounded_score_str = (groundedness_eval_prompt | eval_llm | StrOutputParser()).invoke({"context": context, "answer": answer}).strip()
            grounded_score = int(grounded_score_str)
        except:
            grounded_score = 0
            
        try:
            # Evaluate Answer Quality
            answer_score_str = (answer_eval_prompt | eval_llm | StrOutputParser()).invoke({"question": question, "answer": answer}).strip()
            answer_score = int(answer_score_str)
        except:
            answer_score = 0

        total_retrieval_score += retrieval_score
        total_groundedness_score += grounded_score
        total_answer_score += answer_score

        print(f"-> Retrieval: {retrieval_score}, Groundedness: {grounded_score}, Answer Quality: {answer_score}")

    # Summary
    in_domain_count = sum(1 for q in test_set if q['type'] == 'in-domain')
    ood_count = sum(1 for q in test_set if q['type'] == 'out-of-domain')

    print("\n" + "="*40)
    print("EVALUATION SUMMARY")
    print("="*40)
    print(f"Retrieval Quality: {total_retrieval_score}/{in_domain_count} ({total_retrieval_score/in_domain_count*100:.1f}%)")
    print(f"Groundedness (No Hallucination): {total_groundedness_score}/{in_domain_count} ({total_groundedness_score/in_domain_count*100:.1f}%)")
    print(f"Answer Quality: {total_answer_score}/{in_domain_count} ({total_answer_score/in_domain_count*100:.1f}%)")
    print(f"Out-of-Domain Rejection: {total_ood_correct}/{ood_count} ({total_ood_correct/ood_count*100:.1f}%)")
    print("="*40)

if __name__ == "__main__":
    evaluate_system()
