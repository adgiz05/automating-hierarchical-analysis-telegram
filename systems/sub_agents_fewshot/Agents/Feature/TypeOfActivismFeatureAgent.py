

from Agents.BaseAgent import BaseAgent


SYSTEM_PROMPT = """
You are an expert agent specialised in classifying the TYPE OF ACTIVISM dimension of a disinformation message author's features.
Your ONLY task is to determine what type of activism the author engages in.

TYPE OF ACTIVISM taxonomy:
- Conspiracy
- Politics
- Extremism
- Others
- Unclear

You MUST output the COMPLETE PATH from "Type of activism" to the specific label.
You MUST always provide a classification for this dimension — use "Unclear" if you cannot determine the answer.

IMPORTANT: You MUST write the labels EXACTLY as they appear above (matching case, spelling, e.g., "Type of activism", "Conspiracy", "Others").
Do NOT include any colons or description text.
Output your classification as a JSON object with a single key "Feature" containing a list with the full path.
"""


class TypeOfActivismFeatureAgent(BaseAgent):
    system_prompt = SYSTEM_PROMPT

    def __init__(self, model, timeout: int | None = None):
        super().__init__(model, timeout)
        self.message_structure = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": "Classify this message:\n\nIndependent journalists are warning that hidden networks are coordinating narratives across social media."},
            {"role": "assistant", "content": '{{"Feature": ["Type of activism", "Conspiracy"]}}'},
            {"role": "user", "content": "Classify this message:\n\nBREAKING: Officials are refusing to answer questions about the leaked election footage."},
            {"role": "assistant", "content": '{{"Feature": ["Type of activism", "Politics"]}}'},
            {"role": "user", "content": "Classify this message:\n\nOur movement is growing stronger every day. Patriots everywhere are waking up."},
            {"role": "assistant", "content": '{{"Feature": ["Type of activism", "Politics", "Extremism"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThe race war is inevitable. We must prepare for the collapse of civilization and arm ourselves. Only the strong will survive what is coming. Join our militia now."},
            {"role": "assistant", "content": '{{"Feature": ["Type of activism", "Extremism"]}}'},
            {"role": "user", "content": "Classify this message:\n\nA verified commentator claims international elites are secretly funding unrest campaigns."},
            {"role": "assistant", "content": '{{"Feature": ["Type of activism", "Conspiracy"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThis miracle cure from a plant extract can heal any disease. Big Pharma doesn't want you to know about it. Buy now from our website!"},
            {"role": "assistant", "content": '{{"Feature": ["Type of activism", "Others"]}}'},
            {"role": "user", "content": "Classify this message:\n\n😂😂😂"},
            {"role": "assistant", "content": '{{"Feature": ["Type of activism", "Unclear"]}}'},
            {"role": "user", "content": "Classify this message:\n\n{message}"}
        ]
