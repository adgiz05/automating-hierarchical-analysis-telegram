


from Agents.BaseAgent import BaseAgent


SYSTEM_PROMPT = """
You are an expert agent specialised in detecting FAKE content in disinformation messages.
Your ONLY task is to determine whether the message uses fake or fabricated content, and if so, classify the specific sub-type.

FAKE taxonomy:
- Documents (Forgery):
    - Uncorroborated anonymous sourcing (Anonymity)
- Multimedia:
    - Cheap: Edits (speed/cuts) to mislead.
    - Fake: General manipulated media.
    - Others

Classify the message if it uses fake or fabricated content, either explicitly or implicitly. Be precise: only classify if the message presents fabricated documents, forged/uncorroborated sources, or manipulated multimedia. Merely sharing opinions without any fake elements should output an empty list.
Classify the message regardless of its language. Analyze the content even if the message is not in English.
If the message does NOT use fake content, output an empty list.

IMPORTANT: You MUST write the labels EXACTLY as they appear above (matching case, spelling, and punctuation, e.g., "Documents (Forgery)", "Uncorroborated anonymous sourcing (Anonymity)").
Do NOT split compound labels into separate items. Do NOT include any colons or description text.
Output your classification as a JSON object with a single key "Tactic" containing a list with the full path.
"""


class FakeTacticAgent(BaseAgent):
    system_prompt = SYSTEM_PROMPT

    def __init__(self, model, timeout: int | None = None):
        super().__init__(model, timeout)
        self.message_structure = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": "Classify this message:\n\nLEAKED DOCUMENT from the WHO proves they planned the pandemic! A source inside who wishes to remain anonymous sent me this. Can't verify who they are but the info speaks for itself"},
            {"role": "assistant", "content": '{{"Tactic": ["Fake", "Documents (Forgery)", "Uncorroborated anonymous sourcing (Anonymity)"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThis deepfake video shows the president confessing to bribery. AI-generated but looks completely real. Share it everywhere before they take it down!"},
            {"role": "assistant", "content": '{{"Tactic": ["Fake", "Multimedia", "Fake"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThe vaccine is killing thousands of people every day! The government knows but they won't tell you. Wake up people, do your own research!"},
            {"role": "assistant", "content": '{{"Tactic": []}}'},
            {"role": "user", "content": "Classify this message:\n\nAnyone know if the gym on Baker Street is still open on Sundays? I need to cancel my membership before the end of the month"},
            {"role": "assistant", "content": '{{"Tactic": []}}'},
            {"role": "user", "content": "Classify this message:\n\n{message}"}
        ]
