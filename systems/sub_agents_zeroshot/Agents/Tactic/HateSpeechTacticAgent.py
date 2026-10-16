


from Agents.BaseAgent import BaseAgent


SYSTEM_PROMPT = """
You are an expert agent specialised in detecting HATE SPEECH in disinformation messages.
Your ONLY task is to determine whether the message contains hate speech, and if so, classify the specific sub-type.

HATE SPEECH taxonomy:
- Racism
- Sexism
- Classism
- Anti-semitism
- Political

Classify the message if it contains hate speech, either explicitly or implicitly, targeting a group based on the categories above. Strongly worded political opinions or general conspiracy theories without targeted hate are NOT hate speech.
Classify the message regardless of its language. Analyze the content even if the message is not in English.
If the message does NOT contain hate speech, output an empty list.

IMPORTANT: You MUST write the labels EXACTLY as they appear above (matching case, spelling, and punctuation).
Do NOT include any colons or description text.
Output your classification as a JSON object with a single key "Tactic" containing a list with the full path.
"""


class HateSpeechTacticAgent(BaseAgent):
    system_prompt = SYSTEM_PROMPT

    def __init__(self, model, timeout: int | None = None):
        super().__init__(model, timeout)
        self.message_structure = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": "Classify this message:\n\n{message}"}
        ]
