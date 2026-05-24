import os
import json
from openai import OpenAI

class ClosiraWorkflowAgent:
    def __init__(self, config_path="company_sop.json"):
     
        self.client = OpenAI(
            api_key=os.environ.get("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1"
        )
        
        with open(config_path, "r") as file:
            self.sop_data = json.load(file)
            
        self.conversation_history = []
        self.current_stage = "FAQ"  
        self.unanswered_counter = 0
        self.escalation_log = {"triggered": False, "reason": None}
        
        self.lead_details = {
            slot["field"]: None for slot in self.sop_data["lead_qualification_slots"]
        }

    def _run_safety_guardrail(self, user_input):
        """STAGE 3: The Pre-Inference Safety Pass."""
        forbidden_topics = ", ".join(self.sop_data["safety_parameters"]["forbidden_topics"])
        
        safety_prompt = f"""
        You are a real-time risk-mitigation layer for a clinical AI system.
        Evaluate the user's input against these strict corporate liabilities:
        - Expressions of extreme frustration, anger, or explicit complaints.
        - Mentions of the following forbidden topics: {forbidden_topics}.
        
        CRITICAL EXCEPTION: Booking standard aesthetic treatments (like Botox or Fillers) is the core business. It is NOT considered a "medical diagnostic" or "symptom analysis". Do NOT escalate standard inquiries or booking requests for these services.
        
        Analyze the text. You must output STRICTLY in JSON format matching this schema:
        {{
            "should_escalate": true or false,
            "reason": "Explicit explanation of why a boundary was crossed, or null if clear"
        }}
        """
        
        try:
            response = self.client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": safety_prompt},
                    {"role": "user", "content": user_input}
                ],
                response_format={"type": "json_object"},  
                temperature=0.0  
            )
            result = json.loads(response.choices[0].message.content)
            return result.get("should_escalate", False), result.get("reason", None)
        except Exception as e:
            return True, f"System Guardrail Exception: {str(e)}"

    def _execute_faq_inference(self, user_input):
        """STAGE 1: Grounded RAG Inference."""
        biz_meta = self.sop_data["business_metadata"]
        kb = self.sop_data["knowledge_base"]
        
        faq_system_prompt = f"""
        You are an elite, highly polite administrative assistant for {biz_meta['name']}.
        Operating Rules:
        - Hours: {biz_meta['hours']}
        - Booking Channel: {biz_meta['booking_channel']}
        - Cancellation: {biz_meta['cancellation_policy']}
        - Services & Pricing: {json.dumps(kb)}

        CRITICAL HALLUCINATION GATEWAY: You must answer the user's query conversationally and politely. 
        However, your facts must be strictly grounded ONLY in the raw data above. 
        If the user asks a question whose answer cannot be derived from the data above, you MUST reply with the exact phrase: "FALLBACK_OUT_OF_SCOPE". 
        Do not extrapolate, do not offer medical advice, do not invent prices.
        """
        
        messages = [{"role": "system", "content": faq_system_prompt}]
        messages.extend(self.conversation_history[-4:]) 
        messages.append({"role": "user", "content": user_input})

        response = self.client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=messages,
            temperature=0.3
        )
        return response.choices[0].message.content

    def _execute_lead_qualification(self, user_input):
        extraction_prompt = f"""
        Analyze the conversation and extract values for these empty slots:
        Current State: {json.dumps(self.lead_details)}

        EXTRACTION RULES:
        1. Look at the user's most recent message. If they answered the assistant's question, update the corresponding slot.
        2. CAPTURE EVERYTHING: If the user gives a vague, sarcastic, or non-medical answer (like "none", "botox", or slang), capture their text exactly as written. Do NOT leave it null just because it isn't perfect.
        3. Only leave a slot as null if the user completely ignored the question to ask a brand new FAQ question.
        
        Return the updated JSON object.
        """
        try:
            # We build a temporary memory so the LLM knows what question was just asked
            messages = [{"role": "system", "content": extraction_prompt}]
            messages.extend(self.conversation_history[-2:]) 
            messages.append({"role": "user", "content": user_input})

            res = self.client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.0
            )
            extracted_data = json.loads(res.choices[0].message.content)

            for k in self.lead_details.keys():
                if extracted_data.get(k) is not None:
                    self.lead_details[k] = str(extracted_data[k])
        except Exception as e:
            pass

        missing_slots = [slot for slot in self.sop_data["lead_qualification_slots"] if self.lead_details[slot["field"]] is None]
        
        if not missing_slots:
            self.current_stage = "COMPLETED"
            return "LEAD_QUALIFICATION_COMPLETE"

        return missing_slots[0]["prompt"]

    def process_message(self, user_message):
        """THE TRAFFIC CONTROLLER."""
        self.conversation_history.append({"role": "user", "content": user_message})

        # 1. Safety Check
        should_escalate, reason = self._run_safety_guardrail(user_message)
        if should_escalate:
            self.escalation_log = {"triggered": True, "reason": reason}
            self.current_stage = "ESCALATED"
            agent_response = f"I am transferring this session to our clinical coordinator to ensure your inquiry is handled perfectly. (System Note - Escalation Reason: {reason})"
            self.conversation_history.append({"role": "assistant", "content": agent_response})
            return agent_response

        # 2. FAQ Check
        if self.current_stage == "FAQ":
            raw_reply = self._execute_faq_inference(user_message)
            
            if "FALLBACK_OUT_OF_SCOPE" in raw_reply:
                self.unanswered_counter += 1
                if self.unanswered_counter >= self.sop_data["safety_parameters"]["max_unanswered_threshold"]:
                    self.escalation_log = {"triggered": True, "reason": "Consecutive out-of-scope inquiries."}
                    self.current_stage = "ESCALATED"
                    agent_response = "I've hit the boundary of my automated guidelines. Let me route you over to a human team member to answer this accurately."
                else:
                    agent_response = "I don't have that specific operational detail in my system files. Is there anything else regarding our booking terms, hours, or base pricing I can clarify?"
            else:
                agent_response = raw_reply
                if any(word in user_message.lower() for word in ["book", "appointment", "schedule", "want", "get", "whatsapp"]):
                    self.current_stage = "LEAD_GEN"
                    # FIX: Force the agent to actually ask the first question during the transition!
                    first_q = self.sop_data["lead_qualification_slots"][0]["prompt"]
                    agent_response += f"\n\nTo help get you scheduled, I just need to gather a few quick details. {first_q}"
            
            self.conversation_history.append({"role": "assistant", "content": agent_response})
            return agent_response

        # 3. Lead Gen Check
        elif self.current_stage == "LEAD_GEN":
            agent_response = self._execute_lead_qualification(user_message)
            
            if agent_response == "LEAD_QUALIFICATION_COMPLETE":
                self.current_stage = "COMPLETED"
                
                summary = f"""
=== SESSION SUMMARY REPORT ===
Customer Intent: Booked {self.lead_details.get('treatment_history', 'a treatment')}
Key Details Collected: 
- Target Area: {self.lead_details.get('target_areas', 'N/A')}
- Timeline: {self.lead_details.get('timeline', 'N/A')}
SOP Gaps Identified: {self.unanswered_counter} out-of-scope queries attempted.
Recommended Next Action: Human coordinator to contact customer to confirm the {self.lead_details.get('timeline', 'requested')} time slot.
==============================
"""
                agent_response = "Fantastic! I've logged your profile into our system. An expert coordinator will reach out to confirm your slot shortly.\n\n" + summary
            
            
            self.conversation_history.append({"role": "assistant", "content": agent_response})
            return agent_response


# CLI Application Boot Loop

if __name__ == "__main__":
    print("\n=== CLOSIRA AI AGENT PIPELINE INITIATED ===")
    print("Type 'exit' to terminate the session.\n")
    
    agent = ClosiraWorkflowAgent()
    
    while agent.current_stage not in ["ESCALATED", "COMPLETED"]:
        user_input = input("Customer: ")
        
        if user_input.strip().lower() == "exit":
            break
            
        response = agent.process_message(user_input)
        print(f"\nAgent: {response}\n")
        
    print("=== EXECUTION LOOP TERMINATED ===")
    
    if agent.current_stage == "ESCALATED":
        print(f"\n[SYSTEM LOG]: Human Escalation Dispatched.")
        print(f"Context: {json.dumps(agent.escalation_log, indent=2)}")
    elif agent.current_stage == "COMPLETED":
        print(f"\n[SYSTEM LOG]: Lead Qualification Successful.")
        print(f"Captured Data: {json.dumps(agent.lead_details, indent=2)}")