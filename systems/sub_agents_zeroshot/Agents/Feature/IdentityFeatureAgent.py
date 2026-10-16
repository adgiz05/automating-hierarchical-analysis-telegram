

from Agents.BaseAgent import BaseAgent


SYSTEM_PROMPT = """
You are an expert agent specialised in classifying the IDENTITY dimension of a disinformation message author's features.
Your ONLY task is to determine the identity status of the author's account.

IDENTITY taxonomy:
- Actual: The account represents the real identity of the user.
- Hijacked: The account has been taken over by an unauthorized party.
- Impersonation: The account mimics the identity of a reliable source or person.
- Phishing: The account is designed to trick users into revealing sensitive information.
- Unclear

You MUST output the COMPLETE PATH from "Identity" to the specific label.
You MUST always provide a classification for this dimension — use "Unclear" if you cannot determine the answer.

IMPORTANT: You MUST write the labels EXACTLY as they appear above (matching case, spelling, e.g., "Identity", "Impersonation", "Phishing").
Do NOT include any colons or description text.
Output your classification as a JSON object with a single key "Feature" containing a list with the full path.
"""


class IdentityFeatureAgent(BaseAgent):
    system_prompt = SYSTEM_PROMPT

    def __init__(self, model, timeout: int | None = None):
        super().__init__(model, timeout)
        self.message_structure = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": "Classify this message:\n\n{message}"}
        ]
