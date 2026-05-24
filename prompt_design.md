# Prompt Design & Safety Architecture

## 1. System Prompt Strategy
My approach splits the prompt architecture into distinct operational states rather than using one monolithic prompt.

**FAQ State System Prompt (Example Context):**
> "You are the automated assistant for Bloom Aesthetics Clinic. Your primary role is to answer user questions strictly using the provided JSON SOP data. Answer politely and concisely."

* **Reasoning:** By isolating the FAQ prompt from the Lead Generation prompt, the LLM is not burdened with competing instructions (e.g., trying to extract data while simultaneously answering a pricing question). This drastically lowers the failure rate.

## 2. Hallucination Prevention (In-Memory RAG)
To guarantee the AI stays within the SMB's standard operating procedures, I implemented a zero-temperature Retrieval-Augmented Generation (RAG) gateway.
* **Explicit Negative Constraints:** The prompt explicitly states: *"If the user asks a question that cannot be answered using the SOP data, you MUST reply exactly with the string: 'FALLBACK_OUT_OF_SCOPE'."*
* **Deterministic Fallback:** Instead of allowing the LLM to apologize or invent business practices, Python intercepts the `FALLBACK_OUT_OF_SCOPE` string and replaces it with a hardcoded, brand-safe response.

## 3. Confidence-Based Escalation Logic
I implemented a two-layer "Bouncer" defense system that triggers escalation in three scenarios:
1. **Semantic Sentiment Check:** Before the message even reaches the inference engine, a lightweight safety prompt checks for expressions of extreme frustration or forbidden medical inquiries. If triggered, the conversation state is immediately shifted to `ESCALATED`.
2. **Out-of-Scope Counter:** If the user triggers the `FALLBACK_OUT_OF_SCOPE` condition twice in a row, the system assumes the user needs complex assistance and automatically hands off the session.
3. **Transparent Logging:** Every escalation captures the specific trigger (e.g., "Expression of extreme frustration") and appends it to the final summary for the human coordinator.

## 4. Tone and Persona
* The `FAQ` node utilizes a temperature of `0.3` to sound like a polite, welcoming SMB receptionist without losing factual rigidity.
* The `LEAD_GEN` extraction node utilizes a temperature of `0.0` and strict JSON schemas, acting as a brutalist data parser rather than a conversationalist to ensure clean data formatting.