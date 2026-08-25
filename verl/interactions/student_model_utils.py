import torch
import asyncio
from typing import List, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer


class StudentModelManager:
    """Manager for student model inference and log probability calculation."""
    
    def __init__(self, model_path: str, device: str = "cuda"):
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model.eval()
    
    @torch.no_grad()
    async def compute_candidate_log_probs(
        self,
        history: List[dict],
        teacher_action: str,
        candidate_steps: List[str]
    ) -> List[float]:
        """Compute log probabilities for each candidate step.
        
        Args:
            history: Conversation history
            teacher_action: Teacher's current action/guidance
            candidate_steps: List of candidate next steps
            
        Returns:
            List of log probabilities for each candidate
        """
        log_probs = []
        
        # Construct context from history and teacher action
        context = self._build_context(history, teacher_action)
        
        for candidate in candidate_steps:
            # Tokenize context and candidate
            context_ids = self.tokenizer.encode(context, return_tensors="pt")
            candidate_ids = self.tokenizer.encode(candidate, add_special_tokens=False, return_tensors="pt")
            
            # Concatenate
            input_ids = torch.cat([context_ids, candidate_ids], dim=1).to(self.model.device)
            
            # Get model outputs
            outputs = self.model(input_ids)
            logits = outputs.logits
            
            # Calculate log probability of the candidate
            candidate_log_prob = 0.0
            for i in range(candidate_ids.shape[1]):
                token_id = candidate_ids[0, i]
                token_logits = logits[0, context_ids.shape[1] + i - 1]
                token_log_probs = torch.log_softmax(token_logits, dim=-1)
                candidate_log_prob += token_log_probs[token_id].item()
            
            log_probs.append(candidate_log_prob)
        
        return log_probs
    
    def _build_context(self, history: List[dict], teacher_action: str) -> str:
        """Build context string from history and teacher action."""
        context_parts = []
        for msg in history:
            role = msg.get("role", "")
            content = msg.get("content", "")
            context_parts.append(f"{role}: {content}")
        
        if teacher_action:
            context_parts.append(f"teacher: {teacher_action}")
        
        return "\n".join(context_parts) + "\nstudent:"
