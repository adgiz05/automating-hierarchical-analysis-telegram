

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
            {"role": "user", "content": "Classify this message:\n\nThe mainstream media keeps hiding the truth about what is really happening behind closed doors."},
            {"role": "assistant", "content": '{{"Feature": ["Identity", "Actual"]}}'},
            {"role": "user", "content": "Classify this message:\n\nA verified commentator claims international elites are secretly funding unrest campaigns."},
            {"role": "assistant", "content": '{{"Feature": ["Identity", "Actual"]}}'},
            {"role": "user", "content": "Classify this message:\n\nWARNING: My account was taken over last week! Someone is now posting anti-vaccine content using my profile. Everything posted since Monday is NOT me. Please report this account!"},
            {"role": "assistant", "content": '{{"Feature": ["Identity", "Hijacked"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThis account is pretending to be Dr. García from Hospital La Paz. The real doctor has confirmed this is a fake profile spreading medical misinformation in her name."},
            {"role": "assistant", "content": '{{"Feature": ["Identity", "Impersonation"]}}'},
            {"role": "user", "content": "Classify this message:\n\nURGENT: Your bank account has been compromised! Click here to verify your identity and secure your funds immediately: https://secure-bank-login.xyz/verify"},
            {"role": "assistant", "content": '{{"Feature": ["Identity", "Phishing"]}}'},
            {"role": "user", "content": "Classify this message:\n\nIndependent journalists are warning that hidden networks are coordinating narratives across social media."},
            {"role": "assistant", "content": '{{"Feature": ["Identity", "Unclear"]}}'},
            {"role": "user", "content": "Classify this message:\n\n😂😂😂"},
            {"role": "assistant", "content": '{{"Feature": ["Identity", "Unclear"]}}'},
            {"role": "user", "content": "Classify this message:\n\n{message}"}
        ]
